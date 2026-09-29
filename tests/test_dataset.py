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
