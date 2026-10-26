"""swp.live (26 Oct): per-t0 features must reproduce the offline dataset, blank exactly the hidden hours,
and the saved regime models must give back what was predicted at training time."""
import numpy as np
import pandas as pd
import yaml

from swp.features import dataset as D
from swp.live import features as LF

CFG = yaml.safe_load(open(__file__.replace("tests/test_live.py", "configs/trained_baselines.yaml")))
CFG = dict(CFG, dataset=dict(CFG["dataset"], compression=True))


def _frame(n_days=480, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2015-01-01", periods=24 * n_days, freq="1h", tz="UTC", unit="ns")
    n = len(idx)
    v = 400 + 80 * np.sin(np.arange(n) / 150) + rng.normal(0, 20, n)
    fr = pd.DataFrame({"V": v, "N": np.exp(rng.normal(1.5, 0.4, n)), "T": np.exp(rng.normal(11, 0.5, n)),
                       "Bt": np.abs(rng.normal(6, 2, n)), "Bz": rng.normal(0, 3, n)}, index=idx).astype("float32")
    gaps = rng.random(n) < 0.25                                          # ACE-like missing hours
    fr.loc[gaps, ["V", "N", "T"]] = np.nan
    fr.index.name = "time"
    return fr


def _t0s(fr, k=5):
    return fr.index[LF.HIST_H + np.array([0, 7, 100, 333, 1500])[:k]]


def test_features_at_matches_offline_build():
    fr = _frame()
    ds, meta = D.build(fr, CFG)
    t0 = _t0s(fr)
    live = LF.features_at(fr, t0, CFG)
    assert live["names"] == meta["feature_names"]
    off = pd.Index(pd.to_datetime(ds["t0"], utc=True)).get_indexer(t0)
    assert (off >= 0).all()
    np.testing.assert_allclose(live["X"], ds["X_tab"][off], rtol=1e-5, atol=1e-4, equal_nan=True)
    np.testing.assert_allclose(live["base"], ds["base"][off], rtol=1e-6)
    lag = CFG["dataset"]["availability_lag_h"]
    for j, p in enumerate(ds["pos"][off]):                                 # NN window = last 168 usable rows
        np.testing.assert_allclose(live["channels"][j], ds["channels"][p - lag - 167:p - lag + 1], equal_nan=True)


def test_hide_h_blanks_only_the_last_hours():
    """hide_h = g at t0 must equal the offline features of a frame where the g rows before the last
    usable one (t0 - lag - g + 1 ... t0 - lag) are missing."""
    fr = _frame()
    t0 = _t0s(fr, 3)
    lag = CFG["dataset"]["availability_lag_h"]
    for g in (1, 6):
        live = LF.features_at(fr, t0, CFG, hide_h=g)
        for j, t in enumerate(t0):
            f2 = fr.copy()
            p = f2.index.get_loc(t)
            f2.iloc[p - lag - g + 1:p - lag + 1] = np.nan
            ds, _ = D.build(f2, CFG, positions=[p])
            np.testing.assert_allclose(live["X"][j], ds["X_tab"][0], rtol=1e-5, atol=1e-4, equal_nan=True)
        names = live["names"]
        v = fr["V"].to_numpy()
        p0 = fr.index.get_loc(t0[0])
        # V_lag0 is the last valid speed at or before t0 - lag - g (forward fill), never a hidden hour
        last = p0 - lag - g
        while not np.isfinite(v[last]):
            last -= 1
        assert np.isclose(live["X"][0, names.index("V_lag0")], v[last])
        assert np.isnan(live["channels"][0, -g:, 0]).all()


def test_regime_loader_reproduces_training(tmp_path):
    import xgboost as xgb
    from sklearn.linear_model import Ridge

    from swp.live.models import Regime
    from swp.models.ridge import Preproc
    rng = np.random.default_rng(1)
    n, F, H = 400, 6, 3
    X = rng.normal(size=(n, F)).astype(np.float32)
    X[rng.random((n, F)) < 0.1] = np.nan
    base = rng.normal(450, 50, n)
    EXP = {"med": np.zeros((H, F)), "mu": np.zeros((H, F)), "sd": np.zeros((H, F)), "coef": np.zeros((H, F)),
           "intercept": np.zeros(H), "alpha": np.zeros(H)}
    P0, E0 = np.zeros((n, H)), np.zeros((n, H))
    for k in range(1, H + 1):
        y = (np.nan_to_num(X[:, 0]) + rng.normal(0, 0.5, n) > 0).astype(np.float32)
        b = xgb.train({"objective": "binary:logistic", "max_depth": 2}, xgb.DMatrix(X, y), 20)
        b.set_attr(best_iteration="14")
        b.save_model(tmp_path / f"detector_lead_{k:02d}.json")
        P0[:, k - 1] = b.predict(xgb.DMatrix(X), iteration_range=(0, 15))
        pre = Preproc().fit(X)
        m = Ridge(alpha=1.0).fit(pre.transform(X), rng.normal(0, 30, n))
        E0[:, k - 1] = base + m.predict(pre.transform(X))
        EXP["med"][k - 1], EXP["mu"][k - 1], EXP["sd"][k - 1] = pre.med, pre.mu, pre.sd
        EXP["coef"][k - 1], EXP["intercept"][k - 1] = m.coef_, m.intercept_
    np.savez(tmp_path / "expert.npz", **EXP)
    P, E = Regime(tmp_path, H).predict(X, base)
    np.testing.assert_allclose(P, P0, atol=1e-6)
    np.testing.assert_allclose(E, E0, atol=1e-3)


def test_keep_restores_only_kept_columns():
    """rtsw fill (task 30): with keep=("V",) the hidden hour keeps its speed and loses N, T, Bt, Bz."""
    fr = _frame()
    t0 = _t0s(fr, 2)
    lag = CFG["dataset"]["availability_lag_h"]
    live = LF.features_at(fr, t0, CFG, hide_h=1, keep=("V",))
    for j, t in enumerate(t0):
        f2 = fr.copy()
        p = f2.index.get_loc(t)
        f2.iloc[p - lag, 1:] = np.nan                                   # N T Bt Bz of the hidden hour
        ds, _ = D.build(f2, CFG, positions=[p])
        np.testing.assert_allclose(live["X"][j], ds["X_tab"][0], rtol=1e-5, atol=1e-4, equal_nan=True)
    noisy = LF.features_at(fr, t0, CFG, hide_h=1, keep=("V",), noise={"V": 5.0})
    names = live["names"]
    v0 = fr["V"].to_numpy()[fr.index.get_loc(t0[0]) - lag]
    if np.isfinite(v0):
        d = noisy["X"][0, names.index("V_lag0")] - live["X"][0, names.index("V_lag0")]
        assert 0 < abs(d) < 30
