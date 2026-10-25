import numpy as np
import pandas as pd

from swp.data import frame as F
from swp.data.omni import apply_calibration, calibration_factors, clean, parse_omni2


def _rec(y, d, h, B=5.0, bz=-1.0, T=1e5, N=5.0, V=400.0):
    w = [0.0] * 55
    w[0], w[1], w[2] = y, d, h
    w[8], w[16], w[22], w[23], w[24] = B, bz, T, N, V
    return " ".join(f"{x:g}" for x in w)


def test_parse_omni2_fill_values_and_time():
    txt = "\n".join([_rec(1975, 1, 0), _rec(1975, 1, 1, V=9999.0, N=999.9, T=9999999.0),
                     _rec(1975, 32, 23, B=999.9, bz=999.9), "garbage line"])
    df = parse_omni2(txt)
    assert list(df.index) == list(pd.to_datetime(["1975-01-01 00:00", "1975-01-01 01:00", "1975-02-01 23:00"], utc=True))
    assert df.V.iloc[0] == 400.0 and np.isnan(df.V.iloc[1]) and np.isnan(df.N.iloc[1]) and np.isnan(df["T"].iloc[1])
    assert np.isnan(df.Bt.iloc[2]) and np.isnan(df.Bz.iloc[2]) and df.V.iloc[2] == 400.0


def test_frame_splices_omni_before_cut_and_ace_after(monkeypatch):
    idx_o = pd.date_range("1999-12-31 20:00", periods=10, freq="1h", tz="UTC")
    om = pd.DataFrame({"V": 300.0, "N": 1.0, "T": 1e4, "Bt": 1.0, "Bz": 0.0}, index=idx_o)
    idx_a = pd.date_range("1999-12-31 22:00", periods=10, freq="1h", tz="UTC")
    ace = pd.DataFrame({"V": 500.0, "N": 2.0, "T": 2e5, "Bt": 6.0, "Bz": 1.0}, index=idx_a).astype("float32")
    ace.index = ace.index.as_unit("ns")
    ace.index.name = "time"
    real = F.load_frame
    monkeypatch.setattr(F, "load_omni", lambda p: om)
    monkeypatch.setattr(F, "load_frame", lambda cfg, source=None: ace if source == "ace_rtsw" else real(cfg, source))
    out = real({"source": "omni+ace_rtsw", "omni_until": "2000-01-01"})
    assert out.index.is_monotonic_increasing and out.index.freq == pd.Timedelta("1h")
    assert (out.loc[:"1999-12-31 23:00", "V"] == 300).all()                     # OMNI before the cut
    assert (out.loc["2000-01-01":, "V"] == 500).all()                            # ACE from the cut on
    assert list(out.columns) == F.CHANNELS + ["src_omni"]
    assert (out.loc[:"1999-12-31 23:00", "src_omni"] == 1).all() and (out.loc["2000-01-01":, "src_omni"] == 0).all()
    assert np.allclose(out.attrs["omni_calibration"]["N"], 1.0)                 # < 100 overlap hours: no rescaling


def test_clean_and_calibration_per_speed_bin():
    idx = pd.date_range("2005-01-01", periods=600, freq="1h", tz="UTC")
    v = np.r_[np.full(200, 300.0), np.full(200, 400.0), np.full(200, 600.0)]
    om = pd.DataFrame({"V": v, "N": 10.0, "T": 1e5, "Bt": 5.0, "Bz": 0.0}, index=idx)
    ace = om.copy()
    ace["N"] = np.r_[np.full(200, 12.0), np.full(200, 10.0), np.full(200, 8.0)]   # ACE / OMNI = 1.2, 1.0, 0.8
    ace["T"] = 2e5
    fac = calibration_factors(om, ace, ["2005-01-01", "2005-12-31"])
    assert np.allclose(fac["T"], 2.0)
    cal = apply_calibration(om, fac)
    assert np.allclose(cal.N.to_numpy(), ace.N.to_numpy()) and np.allclose(cal.V, om.V)
    f = np.interp([325.0, 337.5, 350.0], fac["v"], fac["N"])                       # continuous between bins
    assert f[0] >= f[1] >= f[2] and f[0] <= 1.2 + 1e-9 and f[2] >= 1.0 - 1e-9
    assert fac["N_by_year"] == {2005: 1.0}
    bad = om.iloc[:3].copy()
    bad["V"] = [150.0, 500.0, 1500.0]
    bad["N"] = [5.0, 150.0, 5.0]
    c = clean(bad)
    assert np.isnan(c.V.iloc[0]) and np.isnan(c.V.iloc[2]) and c.V.iloc[1] == 500 and np.isnan(c.N.iloc[1])


def test_omni_era_feature_in_dataset():
    import yaml

    from swp.features import dataset as D
    cfg = yaml.safe_load(open(__file__.replace("tests/test_omni.py", "configs/trained_baselines.yaml")))
    idx = pd.date_range("1999-09-01", periods=24 * 200, freq="1h", tz="UTC")
    fr = pd.DataFrame({"V": 400.0, "N": 5.0, "T": 1e5, "Bt": 5.0, "Bz": 0.0}, index=idx).astype("float32")
    fr["src_omni"] = (fr.index < pd.Timestamp("2000-01-01", tz="UTC")).astype("float32")
    ds, meta = D.build(fr, cfg)
    x = ds["X_tab"][:, meta["feature_names"].index("omni_era")]
    t0 = pd.to_datetime(ds["t0"], utc=True)
    assert set(np.unique(x)) <= {0.0, 1.0}
    assert (x[t0 >= pd.Timestamp("2000-01-01 01:00", tz="UTC")] == 0).all()
