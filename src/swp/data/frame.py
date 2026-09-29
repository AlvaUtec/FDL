"""Canonical hourly frame used by the trained models.

Columns (NaN = missing): V [km/s], N [cm^-3], T [K], Bt [nT], Bz [nT].
Both sources are labelled by the start of the hour (NOAA convention).
"""
import pandas as pd

from ..paths import DATA
from .ace_l2 import load_l2_hourly
from .ace_rtsw import load_rtsw

CHANNELS = ["V", "N", "T", "Bt", "Bz"]


def load_frame(data_cfg, source=None):
    source = source or data_cfg["source"]
    if source == "ace_rtsw":
        d = load_rtsw(DATA / data_cfg["rtsw_dir"], products=("swepam", "mag"))
        out = pd.DataFrame({"V": d["Vp"], "N": d["Np"], "T": d["Tp"], "Bt": d["Bt"], "Bz": d["Bz_gsm"]})
    elif source == "ace_l2_hourly":
        d = load_l2_hourly(DATA / data_cfg["l2_hourly_file"])
        # RTN normal component used as the out-of-ecliptic proxy for Bz
        out = pd.DataFrame({"V": d["Vp"], "N": d["Np"], "T": d["Tp"], "Bt": d["Bmag"], "Bz": d["B_rtn_n"]})
    else:
        raise ValueError(source)
    out = out.asfreq("1h").astype("float32")
    out.index = out.index.as_unit("ns")
    out.index.name = "time"
    return out
