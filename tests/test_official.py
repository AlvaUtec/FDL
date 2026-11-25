"""16 Nov: official Benchlab score (mean over leads of sqrt(RMSE * weighted RMSE)) and the linear calibration
applied after blend + regime (rules["calib"])."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from swp.eval import metrics as M
from swp.live import blend as BL

from test_live_avg import A, B, ENS, H, T0, fake_bundle, one, patched  # noqa: F401  (fixture)
from swp.live import forecast as F


def test_perfect_is_zero():
    y = np.random.default_rng(0).uniform(300, 800, (50, 72))
    assert M.official_score(y, y) == 0.0


def test_one_lead_is_geometric_mean_of_rmse_and_trmse():
    rng = np.random.default_rng(1)
    y = rng.uniform(300, 800, (200, 1))
    p = y + rng.normal(30, 40, y.shape)
    s = M.official_score(y, p, weight="timse")
    assert np.isclose(s, np.sqrt(M.rmse(y[:, 0], p[:, 0]) * np.sqrt(M.timse(y[:, 0], p[:, 0]))))
    s = M.official_score(y, p)                                  # M1: the default is the published scorer
    assert np.isclose(s, np.sqrt(M.rmse(y[:, 0], p[:, 0]) * np.sqrt(M.timse_percentile(y[:, 0], p[:, 0]))))


def test_score_is_mean_of_lead_scores_and_ignores_missing():
    rng = np.random.default_rng(2)
    y = rng.uniform(300, 800, (100, 3))
    p = y + rng.normal(0, 50, y.shape)
    y2 = y.copy()
    y2[5, 1] = np.nan
    each = [M.official_score(y2[:, [k]], p[:, [k]]) for k in range(3)]
    assert np.isclose(M.official_score(y2, p), np.mean(each))


@pytest.mark.parametrize("w", ["timse", "v", "v2"])
def test_weights_mean_one_or_timse(w):
    y = np.random.default_rng(3).uniform(300, 800, 500)
    wt = M.official_weights(y, w)
    assert wt.shape == y.shape and np.all(wt > 0)
    if w != "timse":
        assert np.isclose(wt.mean(), 1.0)


def test_calibrate_identity_and_shift():
    y = np.linspace(350, 700, 72)
    assert np.allclose(BL.calibrate(y, {"a": [0, 0, 0], "b": [1, 1, 1]}), y)
    assert BL.calibrate(y, None) is y
    out = BL.calibrate(y, {"a": [-10, -20, -30], "b": [1, 0.9, 1], "center": 400})
    assert np.allclose(out[:24], y[:24] - 10)
    assert np.allclose(out[24:48], y[24:48] - 20 - 0.1 * (y[24:48] - 400))
    assert np.allclose(out[48:], y[48:] - 30)


def test_forecast_applies_calib_from_rules(patched, tmp_path):
    cal = {"a": [-10, -20, -30], "b": [1, 0.9, 1], "center": 400}
    y0, d0 = F.forecast(T0, fake_bundle({**A, "members": [A, B]}), tmp_path / "a", source="archive", archive={"frame": None})
    y1, d1 = F.forecast(T0, fake_bundle({**A, "members": [A, B]}), tmp_path / "b", source="archive", archive={"frame": None},
                        rules_override={"calib": cal})
    assert np.allclose(y1, BL.calibrate(y0, cal))
    assert d1["level"] == "cand: blend + regime (mean of 2) + calib" and "calib" not in d0["level"]


def test_closed_form_grid_matches_direct_scoring():
    """official_check.py scores the calibration grid in closed form; it must equal calibrate + official_blocks."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "live" / "official_check.py"
    src = path.read_text()
    ns = {}
    # only the pure helpers (the script's imports need Engaging data); exec the two functions in isolation
    code = src[src.index("def block_stats"):src.index("def fit_calib")]
    exec("import numpy as np\nH = 72\nCENTER = 400.0\nfrom swp.eval.metrics import block_index, official_weights\n" + code, ns)
    rng = np.random.default_rng(4)
    t0 = pd.date_range("2024-01-01", periods=400, freq="6h", tz="UTC")
    Y = rng.uniform(300, 800, (400, 72))
    P = Y + rng.normal(40, 60, Y.shape)
    a, b = -25.0, 0.9
    for w in ("timse", "pct"):
        grid = ns["scores_grid"](ns["block_stats"](Y, P, t0, w), a, b - 1.0)
        direct = M.official_blocks(Y, BL.calibrate(P, {"a": [a] * 3, "b": [b] * 3, "center": 400}), t0, weight=w)
        assert np.allclose(np.nanmean(grid, axis=1), direct.score.to_numpy())


def _script_ns(*slices):
    """Pure helpers of official_check.py (its imports need Engaging data): exec the given source slices."""
    src = (Path(__file__).resolve().parents[1] / "scripts" / "live" / "official_check.py").read_text()
    ns = {}
    exec("import numpy as np\nimport pandas as pd\nH = 72\nCENTER = 400.0\nWEIGHTS = ('timse', 'v', 'v2')\n"
         "from swp.eval.metrics import block_index, official_blocks, official_weights\n"
         + "\n".join(src[src.index(a):src.index(b)] for a, b in slices), ns)
    return ns


def test_b0_table_scores_common_pairs_and_pairs_with_the_reference():
    """18 Nov, B0: every (run, model) is scored on the pairs all of them have; paired columns vs the reference run."""
    ns = _script_ns(("def paired", "# B0: run ->"), ("def b0_table", "def b0(out)"))
    rng = np.random.default_rng(5)
    t0 = pd.date_range("2024-01-01", periods=400, freq="6h", tz="UTC")
    Y = rng.uniform(300, 800, (400, 72))
    P = {("timse", "ridge"): Y + rng.normal(40, 60, Y.shape), ("mse", "ridge"): Y + rng.normal(0, 50, Y.shape)}
    P[("mse", "ridge")][:20, :5] = np.nan                      # missing predictions: dropped for both runs
    rows, blocks = ns["b0_table"](Y, P, t0, lambda run, model: ("timse", model))
    R = pd.DataFrame(rows).set_index("run")
    Yc = Y.copy()
    Yc[:20, :5] = np.nan
    assert np.isclose(R.at["timse", "score"], M.official_blocks(Yc, P[("timse", "ridge")], t0, weight="timse").score.mean())
    assert np.isclose(R.at["mse", "score_v2"], M.official_blocks(Yc, P[("mse", "ridge")], t0, weight="v2").score.mean())
    assert R.at["mse", "ref"] == "timse" and R.at["mse", "mean_%"] < 0 and pd.isna(R.at["timse", "mean_%"])
    assert 30 < R.at["timse", "bias_kms"] < 50 and set(blocks.run) == {"timse", "mse"}
