import numpy as np
import pandas as pd

from swp.eval import Backtest, rmse, timse
from swp.models import Naive, Recurrence27


def test_timse_equals_mse_for_constant_error():
    y = np.random.default_rng(0).normal(400, 80, 500)
    assert np.isclose(timse(y, y + 10), 100.0)


def test_timse_weights_fast_wind_more():
    y = np.array([300.0, 400, 500, 700])
    e_slow = timse(y, y + np.array([50, 0, 0, 0]))
    e_fast = timse(y, y + np.array([0, 0, 0, 50]))
    assert e_fast > e_slow


def _bt():
    idx = pd.date_range("2020-01-01", periods=24 * 80, freq="1h", tz="UTC")
    v = pd.Series(np.arange(len(idx), dtype=float), index=idx)
    return Backtest(v, start="2020-02-01")


def test_no_leakage_naive_uses_t0_minus_lag():
    bt = _bt()
    p = bt.run("naive", Naive())
    # value at position t0-1 repeated; target at t0+k => error = k+1
    assert np.allclose(bt.obs - p, np.arange(1, 73) + 1)


def test_recurrence_source_is_one_rotation_back():
    bt = _bt()
    p = bt.run("r27", Recurrence27())
    assert np.allclose(bt.obs - p, 655)
    assert rmse(bt.obs, p) == 655
