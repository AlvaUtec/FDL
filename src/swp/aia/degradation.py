"""AIA time-dependent degradation correction, ported from aiapy (aiapy.calibrate.degradation, which
itself is adapted from SolarSoft's aia_bp_corrections.pro).

    factor(t) = A_eff(t_e) / A_eff(t_0) * (1 + p1 dt + p2 dt^2 + p3 dt^3)

t_e is the calibration epoch that contains t (the most recent one if several do), t_0 the first epoch
(launch), p1..p3 the interpolation coefficients of epoch t_e and dt = t - T_START(t_e) in days. The
corrected image is image / factor. Coefficients come from the static SSW table of calibration
version 10 (the version aiapy uses by default), downloaded once with fetch_table() and shipped with the
container, so the live run needs no extra network access. The table's last epoch runs to 2030.

We port the formula instead of importing aiapy because aiapy pulls sunpy/reproject/dask, which is
heavy for the CPU container; scripts/aia/get_correction_table.py --check compares both on Engaging.
"""
import hashlib
import re
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

TABLE_NAME = "aia_V10_20201119_190000_response_table.txt"
TABLE_SHA256 = "0a3f2db39d05c44185f6fdeec928089fb55d1ce1e0a805145050c6356cbc6e98"   # as pinned by aiapy
MIRRORS = ["https://soho.nascom.nasa.gov/solarsoft/", "https://hesperia.gsfc.nasa.gov/ssw/",
           "https://raw.githubusercontent.com/LM-SAL/backup-files/refs/heads/aia/static/"]
CALIBRATION_VERSION = 10
DAY_NS = 86400 * 10**9


def fetch_table(dest_dir):
    """Download the V10 correction table (checks the SHA-256 pinned by aiapy). Returns the path."""
    dest = Path(dest_dir) / TABLE_NAME
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == TABLE_SHA256:
        return dest
    errors = []
    for m in MIRRORS:
        url = m + "sdo/aia/response/" + TABLE_NAME
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "FDL"}), timeout=60) as r:
                data = r.read()
        except Exception as e:  # noqa: BLE001
            errors.append(f"{url}: {e}")
            continue
        if hashlib.sha256(data).hexdigest() != TABLE_SHA256:
            errors.append(f"{url}: SHA-256 mismatch")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return dest
    raise RuntimeError("could not fetch the AIA correction table:\n  " + "\n  ".join(errors))


def _parse_times(values):
    """ISO strings ('2010-03-24T00:00:00.000Z') or JSOC style ('2010.03.24_00:00:00_TAI') -> int64 ns UTC."""
    s = pd.Series([str(v).strip() for v in values])
    jsoc = s.str.match(r"^\d{4}\.\d{2}\.\d{2}_")
    s = s.where(~jsoc, s.str.replace(r"^(\d{4})\.(\d{2})\.(\d{2})_(\d{2}:\d{2}:\d{2}(?:\.\d+)?).*$",
                                     r"\1-\2-\3T\4", regex=True))
    t = pd.to_datetime(s.str.replace("Z", "", regex=False), utc=True, errors="coerce", format="ISO8601")
    if t.isna().any():
        raise ValueError(f"unparsed times in correction table: {list(s[t.isna()])[:3]}")
    return t.dt.tz_convert(None).to_numpy().astype("datetime64[ns]").astype(np.int64)


@lru_cache(maxsize=4)
def load_table(path):
    """{wave: dict(t_start, t_stop, eff_area, p1, p2, p3)} for calibration version 10, file order kept."""
    from astropy.io import ascii as aascii
    tab = aascii.read(str(path))
    out = {}
    for wave in (94, 131, 171, 193, 211, 304, 335):
        sel = (np.asarray(tab["WAVE_STR"]).astype(str) == f"{wave}_THIN") & \
              (np.asarray(tab["VER_NUM"]).astype(int) == CALIBRATION_VERSION)
        if not sel.any():
            continue
        t = tab[sel]
        out[wave] = {"t_start": _parse_times(t["T_START"]), "t_stop": _parse_times(t["T_STOP"]),
                     "eff_area": np.asarray(t["EFF_AREA"], float), "p1": np.asarray(t["EFFA_P1"], float),
                     "p2": np.asarray(t["EFFA_P2"], float), "p3": np.asarray(t["EFFA_P3"], float)}
    return out


def factor(wave, obstime, path):
    """Degradation factor for channel `wave` at `obstime` (anything pandas parses, UTC). NaN if unknown."""
    tab = load_table(str(path)).get(int(wave))
    if tab is None:
        return np.nan
    t = pd.Timestamp(obstime)
    t = (t.tz_convert(None) if t.tzinfo else t).value
    inside = np.flatnonzero((t >= tab["t_start"]) & (t < tab["t_stop"]))
    if not inside.size:
        return np.nan
    e = inside[-1]                                      # most recent entry for this epoch (as aiapy)
    dt = (t - tab["t_start"][e]) / DAY_NS
    ratio = tab["eff_area"][e] / tab["eff_area"][0]
    return float(ratio * (1.0 + tab["p1"][e] * dt + tab["p2"][e] * dt ** 2 + tab["p3"][e] * dt ** 3))


def parse_tobs(s):
    s = re.sub(r"Z$", "", str(s or ""))
    return pd.Timestamp(s) if s else None
