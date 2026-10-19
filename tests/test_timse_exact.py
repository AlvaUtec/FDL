import numpy as np
import pandas as pd

from swp.eval import block_table, paired, timse, timse_90d, timse_blocks, timse_weights, verdict
from swp.models.common import TimseWeight


def test_unique_equals_all_without_ties():
    rng = np.random.default_rng(1)
    y = rng.normal(450, 90, 400) + rng.random(400) * 1e-6
    p = y + rng.normal(0, 30, 400)
    assert np.isclose(timse(y, p, "unique"), timse(y, p, "all"))


def test_unique_thresholds_handle_ties():
    y = np.array([1.0, 1.0, 2.0])
    p = y + np.array([1.0, 3.0, 2.0])               # e^2 = 1, 9, 4
    # thresholds 1 and 2: MSE(y>=1) = 14/3, MSE(y>=2) = 4
    assert np.isclose(timse(y, p, "unique"), (14 / 3 + 4) / 2)


def test_weights_reproduce_timse():
    rng = np.random.default_rng(2)
    y = np.round(rng.normal(450, 90, 3000), 0)       # many ties
    e = rng.normal(0, 40, 3000)
    for mode in ("unique", "all"):
        w = timse_weights(y, mode)
        assert np.isclose(np.mean(w * e ** 2), timse(y, y + e, mode))
        assert np.isclose(w.mean(), 1.0)


def test_blocks_and_paired():
    t0 = pd.date_range("2020-01-01", periods=4 * 360, freq="6h", tz="UTC")
    rng = np.random.default_rng(3)
    Y = rng.normal(450, 80, (len(t0), 72))
    ref = Y + rng.normal(0, 60, Y.shape)
    cand = Y + rng.normal(0, 50, Y.shape)
    tb = timse_blocks(Y, cand, t0)
    assert len(tb) >= 4 and np.isfinite(tb.TIMSE).all()
    assert np.isclose(timse_90d(Y, cand, t0), tb.TIMSE.mean())
    table = block_table(Y, {"cand": cand, "ref": ref}, t0)
    res = paired(table, "cand", "ref", n_boot=500)
    assert res["mean_rel"] < 0 and res["frac_blocks_better"] == 1.0 and res["ci_hi"] < 0
    assert verdict(res) == "better"
    assert verdict(paired(table, "ref", "cand", n_boot=500)) == "worse"


def test_timse_weight_block_mode_is_normalized_and_monotone():
    t0 = pd.date_range("2015-01-01", periods=4 * 720, freq="6h", tz="UTC")
    rng = np.random.default_rng(4)
    Y = np.round(np.exp(rng.normal(np.log(430), 0.2, (len(t0), 72))), 1)
    w = TimseWeight().fit(Y, t0=t0, thresholds="unique", block_days=90, issue_hours_utc=[0, 6, 12, 18])
    vals = w(np.sort(Y.ravel()))
    assert np.all(np.diff(vals) >= -1e-6)
    assert abs(vals.mean() - 1) < 0.05
    w2 = TimseWeight.from_dict(w.to_dict())
    assert np.allclose(w2(np.array([400.0, 600.0])), w(np.array([400.0, 600.0])))
