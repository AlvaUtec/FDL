import numpy as np
import pandas as pd

from swp.features import surya


def _fake(tmp_path):
    d = tmp_path / "emb"; d.mkdir()
    t = pd.date_range("2015-01-01", periods=400, freq="6h")
    pd.DataFrame({"time": t, "file": [f"{x:%Y/%m/%Y%m%d_%H%M}.nc" for x in t],
                  "pred_v_4d_kms": np.arange(400.0)}).to_csv(d / "index_task000.csv", index=False)
    e = np.random.default_rng(0).normal(size=(400, 16)).astype(np.float16)
    np.save(d / "emb_task000_0000.npy", e[:150]); np.save(d / "emb_task000_0001.npy", e[150:])
    return d, t


def test_only_past_images_are_used(tmp_path):
    d, t = _fake(tmp_path)
    cfg = {"dirs": [d.name], "lags_h": [0, 24], "n_pca": 4, "availability_lag_h": 1, "max_age_h": 12}
    t0 = pd.DatetimeIndex(["2015-02-01 03:00", "2015-02-01 07:00", "2014-12-01 00:00"]).as_unit("ns").asi8
    X, names, info = surya.build_features(t0, cfg, "2015-03-01", tmp_path)
    v0, v24 = X[:, names.index("surya_v4d_lag0")], X[:, names.index("surya_v4d_lag24")]
    idx = lambda s: float(np.flatnonzero(t == pd.Timestamp(s))[0])      # noqa: E731
    assert v0[0] == idx("2015-02-01 00:00")          # 03:00 - 1 h -> latest image is 00:00
    assert v0[1] == idx("2015-02-01 06:00")          # 07:00 - 1 h -> 06:00 image is usable
    assert v24[1] == idx("2015-01-31 06:00")
    assert np.isnan(X[2]).all()                      # before the first image
    assert X.shape[1] == 2 * (4 + 1) + 1
