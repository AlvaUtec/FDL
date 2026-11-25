"""M1 (25 Nov): the published scorer's TIMSE (percentile thresholds weighted by their width in speed)."""
import numpy as np

from swp.eval import metrics as M


def test_weights_reproduce_the_definition():
    rng = np.random.default_rng(0)
    for n in (3, 37, 356, 2000):
        y = np.round(rng.gamma(9, 50, n) + 250, 1)               # ACE values have one decimal: ties
        p = y + rng.normal(20, 80, n)
        w = M.timse_percentile_weights(y)
        assert np.isclose(np.mean(w * (p - y) ** 2), M.timse_percentile(y, p), rtol=1e-12)
        assert np.all(np.diff(w[np.argsort(y, kind="stable")]) >= -1e-12)      # faster wind never weighs less


def test_definition_by_hand():
    y = np.array([300.0, 400.0, 500.0, 700.0])
    p = y + np.array([10.0, -20.0, 30.0, -40.0])
    q = np.quantile(y, np.linspace(0, 1, 101))
    ref = sum((q[k + 1] - q[k]) * np.mean(((p - y) ** 2)[y >= q[k]]) for k in range(100)) / (700.0 - 300.0)
    assert np.isclose(M.timse_percentile(y, p), ref)
    assert M.timse_percentile(y, y) == 0.0


def test_constant_observations_give_zero_as_in_the_scorer():
    y = np.full(10, 400.0)
    assert M.timse_percentile(y, y + 3) == 0.0 and np.all(M.timse_percentile_weights(y) == 0.0)


def test_default_weight_is_the_published_scorer():
    rng = np.random.default_rng(1)
    Y = rng.uniform(300, 800, (120, 72))
    P = Y + rng.normal(30, 60, Y.shape)
    s = np.mean([np.sqrt(M.rmse(Y[:, k], P[:, k]) * np.sqrt(M.timse_percentile(Y[:, k], P[:, k]))) for k in range(72)])
    assert M.OFFICIAL_WEIGHT == "pct" and np.isclose(M.official_score(Y, P), s)


def test_reproduces_the_scoring_demo():
    """The three baselines of the starter kit's demo (1 Jul -> 27 Sep 2026, 356 cycles): obs / pred matrices built by
    the scorer's own grid code (tests/data/scoring_demo.npz, made by scripts/live/make_demo_fixture.py) and the
    values of its expected_report.json."""
    from pathlib import Path
    z = np.load(Path(__file__).parent / "data" / "scoring_demo.npz")
    obs = z["obs"]
    assert obs.shape == (356, 72)
    for name in ("persistence", "climatology", "recurrence_27d"):
        o, w = M.official_lead_terms(obs, z[name])
        exp = z[f"{name}_expected"]                              # s_final, mean_rmse, mean_trmse
        assert abs(M.official_score(obs, z[name]) - exp[0]) < 1e-4, name
        assert abs(np.nanmean(o) - exp[1]) < 1e-4 and abs(np.nanmean(w) - exp[2]) < 1e-4, name
        assert np.allclose(np.sqrt(o * w), z[f"{name}_s_curve"], atol=1e-5, equal_nan=True)
    assert [round(float(z[f"{k}_expected"][0]), 2) for k in ("persistence", "climatology", "recurrence_27d")] == [
        107.77, 106.46, 93.51]
