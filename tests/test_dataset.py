import numpy as np
import pandas as pd
import yaml

from swp.features import dataset as D

CFG = yaml.safe_load(open(__file__.replace("tests/test_dataset.py", "configs/trained_baselines.yaml")))


def _frame(n_days=200):
    idx = pd.date_range("2016-01-01", periods=24 * n_days, freq="1h", tz="UTC")
    v = np.arange(len(idx), dtype=np.float32) + 300
    return pd.DataFrame({"V": v, "N": 5.0, "T": 1e5, "Bt": 5.0, "Bz": 0.0}, index=idx).astype("float32")


def test_features_only_use_past_and_targets_are_future():
    fr = _frame()
    ds, meta = D.build(fr, CFG)
    names = meta["feature_names"]
    v = fr["V"].to_numpy()
    p = ds["pos"]
    X = ds["X_tab"]
    assert np.allclose(X[:, names.index("V_lag0")], v[p - 1])            # last complete hour
    assert np.allclose(X[:, names.index("V_rot1_+72")], v[p + 72 - D.ROT])
    assert np.allclose(ds["Y"][:, 0], v[p + 1]) and np.allclose(ds["Y"][:, -1], v[p + 72])
    past_only = [n for n in names if not n.startswith(("V_rot", "N_rot", "Bt_rot", "doy"))]
    for n in past_only:                                                  # nothing newer than t0-1
        assert np.nanmax(X[:, names.index(n)] - v[p - 1]) <= 1e-3 or not n.startswith("V_"), n


def test_splits_are_purged():
    cfg = dict(CFG, splits={"train": ["2016-01-01", "2016-04-30"], "val": ["2016-05-01", None]})
    ds, _ = D.build(_frame(), cfg)
    t0 = pd.to_datetime(ds["t0"], utc=True)
    last_train = t0[ds["split"] == 0].max()
    assert last_train + pd.Timedelta(hours=72) <= pd.Timestamp("2016-05-01", tz="UTC")


def test_compression_features_past_only_and_values():
    """X3h: a step in N and Bt at t0 + 1 h must not show up at t0; a step 6 h before t0 must."""
    fr = _frame()
    cfg = dict(CFG, dataset=dict(CFG["dataset"], compression=True))
    ds, meta = D.build(fr, cfg)
    names = meta["feature_names"]
    assert "logPt_3h" in names and "compress_12h" in names
    p = ds["pos"]
    i = len(p) // 2
    k = names.index("logN_rise6h")
    assert abs(ds["X_tab"][i, k]) < 1e-6                                   # constant N -> no rise
    fr2 = fr.copy()
    fr2.iloc[p[i]:, fr2.columns.get_loc("N")] = 20.0                        # step after the last usable row
    fr2.iloc[p[i]:, fr2.columns.get_loc("Bt")] = 15.0
    X2 = D.build(fr2, cfg)[0]["X_tab"]
    assert np.allclose(X2[i], ds["X_tab"][i], equal_nan=True)              # nothing after t0 - 1 h used
    fr3 = fr.copy()
    fr3.iloc[p[i] - 6:, fr3.columns.get_loc("N")] = 20.0                    # step 6 h before t0
    fr3.iloc[p[i] - 6:, fr3.columns.get_loc("Bt")] = 15.0
    X3 = D.build(fr3, cfg)[0]["X_tab"]
    assert X3[i, k] > 0.5 and X3[i, names.index("compress_12h")] > 1.0
    assert X3[i, names.index("logPt_rise6h")] > 0.5


def test_density_relative_is_scale_free():
    """X3i: with density_relative, multiplying N by a constant leaves every feature unchanged."""
    fr = _frame()
    rng = np.random.default_rng(0)
    fr["N"] = (5.0 * np.exp(rng.normal(0, 0.3, len(fr)))).astype("float32")
    cfg = dict(CFG, dataset=dict(CFG["dataset"], compression=True, density_relative=True))
    ds1, meta = D.build(fr, cfg)
    fr2 = fr.copy()
    fr2["N"] = fr2["N"] * 0.4
    ds2, _ = D.build(fr2, cfg)
    names = meta["feature_names"]
    for n in [n for n in names if n.startswith(("N_", "logPdyn_3h"))]:
        j = names.index(n)
        assert np.allclose(ds1["X_tab"][:, j], ds2["X_tab"][:, j], atol=1e-4, equal_nan=True), n
    assert np.allclose(ds1["channels"][:, 1], ds2["channels"][:, 1], atol=1e-4, equal_nan=True)
    cfg_abs = dict(CFG, dataset=dict(CFG["dataset"], compression=True))
    d_abs = D.build(fr2, cfg_abs)[0]["X_tab"][:, names.index("N_last")]
    assert not np.allclose(d_abs, ds2["X_tab"][:, names.index("N_last")], equal_nan=True)     # absolute differs
