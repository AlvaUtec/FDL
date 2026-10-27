"""Canonical hourly frame used by the trained models.

Columns (NaN = missing): V [km/s], N [cm^-3], T [K], Bt [nT], Bz [nT].
Both sources are labelled by the start of the hour (NOAA convention). "omni+ace_rtsw" (Exp X10) splices
OMNI2 hourly before data.omni_until with ACE RTSW after it.
"""
import pandas as pd

from ..paths import DATA
from .ace_l2 import load_l2_hourly
from .ace_rtsw import load_rtsw
from .omni import apply_calibration, calibration_factors, clean, load_omni, summary

CHANNELS = ["V", "N", "T", "Bt", "Bz"]


def load_frame(data_cfg, source=None):
    source = source or data_cfg["source"]
    if source == "ace_rtsw":
        # data.status_max (27 Oct): 0 = nominal hours only (default), 8 = also status 1-8 rows with values
        d = load_rtsw(DATA / data_cfg["rtsw_dir"], products=("swepam", "mag"), status_max=data_cfg.get("status_max", 0))
        out = pd.DataFrame({"V": d["Vp"], "N": d["Np"], "T": d["Tp"], "Bt": d["Bt"], "Bz": d["Bz_gsm"]})
    elif source == "omni+ace_rtsw":
        # Exp X10: OMNI2 hourly before data_cfg["omni_until"] (default 2000-01-01, where v4 training starts),
        # ACE real-time (the scored product) from then on. Models see a longer in-situ history; the
        # validation / test / holdout periods are pure ACE RTSW, as in v4.
        # Treatment (OMNI documentation + literature review, 25 Oct): impossible values -> NaN; N and T
        # rescaled to the ACE real-time scale with a smooth curve in V (median ratios per 25 km/s) over the overlap
        # (data.omni_calibration_period, default 2000-2016); column src_omni = 1 in the OMNI era (the
        # dataset adds it as the feature omni_era: absorbs era offsets, always 0 live). The ~40-60 min
        # bow-shock time shift of OMNI is not undone (small against 72 h).
        ace = load_frame(data_cfg, "ace_rtsw")
        om = clean(load_omni(DATA / data_cfg.get("omni_file", "omni/omni2_hourly.parquet")))
        om.index = om.index.as_unit("ns")
        cut = pd.Timestamp(data_cfg.get("omni_until", "2000-01-01"), tz="UTC")
        fac = calibration_factors(om, ace, data_cfg.get("omni_calibration_period", ["2000-01-01", "2016-12-31"]))
        print("OMNI -> ACE RTSW calibration (smooth in V):", summary(fac), flush=True)
        om = apply_calibration(om[om.index < cut], fac)[CHANNELS].astype("float32")
        ace = ace[ace.index >= cut]
        out = pd.concat([om, ace]).sort_index()
        out = out[~out.index.duplicated()]
        out = out.asfreq("1h").astype("float32")
        out.index = out.index.as_unit("ns")
        out.index.name = "time"
        out["src_omni"] = (out.index < cut).astype("float32")
        out.attrs["omni_calibration"] = fac
        return out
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
