"""ACE Level-2 MAG/SWEPAM (ACE Science Center) loaders.

Time-label convention used everywhere in this repo
--------------------------------------------------
NOAA real-time hourly files (the Benchlab target) label each hourly average by the
START of the hour: row "0000" = mean over [00:00, 01:00). We adopt that convention.
The derived L2 hourly H5 labels by the RIGHT edge, so we shift it by -1 h.
"""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

FEATURES = ["Np", "Tp", "Vp", "V_rtn_r", "V_rtn_t", "V_rtn_n",
            "B_rtn_r", "B_rtn_t", "B_rtn_n", "Bmag", "dBrms"]


def _names(attr):
    return [n.decode() if isinstance(n, bytes) else str(n) for n in attr]


def load_l2_hourly(path, label="left", with_quality=False):
    """Load ACE_AllYears_HourlyCadence.h5 as an hourly DataFrame (UTC index).

    label: "left" (NOAA convention, default) or "right" (as stored in the file).
    with_quality: also return valid_fraction columns suffixed with "_vf".
    """
    path = Path(path)
    with h5py.File(path, "r") as h:
        t = pd.to_datetime(h["data/time_ns"][:], utc=True)
        names = _names(h["data/features"].attrs["feature_names"])
        df = pd.DataFrame(h["data/features"][:], index=t, columns=names)
        if with_quality:
            vf = pd.DataFrame(h["data/valid_fraction"][:], index=t,
                              columns=[f"{n}_vf" for n in names])
            df = df.join(vf)
    if label == "left":
        df.index = df.index - pd.Timedelta(hours=1)
    elif label != "right":
        raise ValueError("label must be 'left' or 'right'")
    df.index.name = "time"
    return df.astype("float32")


def load_l2_64s(path, columns=None, start=None, end=None):
    """Load (a slice of) the native 64 s ACE_AllYears.h5 file.

    For the full 13 M rows this needs ~600 MB RAM; use start/end to slice.
    """
    with h5py.File(path, "r") as h:
        tns = h["data/time_ns"][:]
        names = _names(h["data/features"].attrs["feature_names"])
        i0 = 0 if start is None else int(np.searchsorted(tns, pd.Timestamp(start, tz="UTC").value))
        i1 = len(tns) if end is None else int(np.searchsorted(tns, pd.Timestamp(end, tz="UTC").value))
        X = h["data/features"][i0:i1]
    df = pd.DataFrame(X, index=pd.to_datetime(tns[i0:i1], utc=True), columns=names)
    df.index.name = "time"
    return df if columns is None else df[columns]
