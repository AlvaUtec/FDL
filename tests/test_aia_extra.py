"""aia.extra (9 Nov, DINO stage 1): an extra per-target table joins at the same lags; no change without it."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swp.features import aia  # noqa: E402


def _tables(tmp):
    t = pd.date_range("2020-01-01 00:40", periods=24 * 12, freq="2h", tz="UTC")
    rng = np.random.default_rng(0)
    ch = pd.DataFrame({"target_utc": t.strftime("%Y-%m-%dT%H:%M:%S"), "t_obs": t.astype(str), "quality": 0, "error": "",
                       "kmunet_frac": rng.random(len(t)), "kmunet_frac_cm15": rng.random(len(t))})
    (tmp / "ch_features").mkdir()
    ch.to_parquet(tmp / "ch_features" / "ch_2020.parquet")
    dn = ch[["target_utc", "t_obs", "quality", "error"]].copy()
    dn["dino_cls1"] = np.arange(len(t), dtype=float)
    dn["dino_cm1"] = -np.arange(len(t), dtype=float)
    dn.loc[5, "dino_cls1"] = np.nan
    (tmp / "dino_features").mkdir()
    dn.to_parquet(tmp / "dino_features" / "ch_2020.parquet")
    return t, dn


def test_extra_table_joins_at_the_lags(tmp_path):
    t, dn = _tables(tmp_path)
    acfg = {"extractors": ["kmunet"], "lags_days": [0, 1], "magnetic": False, "global": False}
    t0 = pd.date_range("2020-01-05", periods=20, freq="6h", tz="UTC")
    X0, n0, _ = aia.build_features(t0.as_unit("ns").asi8, acfg, tmp_path)
    X1, n1, info = aia.build_features(t0.as_unit("ns").asi8, {**acfg, "extra": [{"dir": "dino_features", "prefix": "dino_"}]}, tmp_path)
    assert n1[:len(n0)] == n0 and np.array_equal(X1[:, :len(n0)], X0, equal_nan=True)
    assert n1[len(n0):] == ["dino_cls1_lag0d", "dino_cm1_lag0d", "dino_cls1_lag1d", "dino_cm1_lag1d"]
    # lag 0: the latest target with T_OBS <= t0 - 18 min
    tobs = pd.to_datetime(dn.t_obs, utc=True)
    for k, tt in enumerate(t0):
        for lag, col in ((0, len(n0)), (1, len(n0) + 2)):
            i = np.where(tobs <= tt - pd.Timedelta(minutes=18) - pd.Timedelta(days=lag))[0][-1]
            assert X1[k, col] == dn.dino_cls1[i] and X1[k, col + 1] == dn.dino_cm1[i]
    assert info["n_dino_"] == len(dn) - 1
