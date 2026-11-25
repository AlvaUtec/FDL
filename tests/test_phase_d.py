"""Phase D (18 Nov night, claude/fase_d_fdl.md): the rules D2 / D3 as code and the output maps of
scripts/live/phase_d_check.py (the functions are taken by source: the script itself needs the stored predictions)."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
H = 72


def _slice(script, start, end, pre="import numpy as np\nimport pandas as pd\nfrom swp.live import blend as BL\nH = 72\nimport types\nPC = types.SimpleNamespace(HEAD_T='y8', HEAD_W='timse', ALT=(('y0', 'timse'), ('y8', 'v'), ('y8', 'v2')), ALT_LABEL='y0 / v / v2')\n"):
    src = (ROOT / "scripts" / "live" / script).read_text()
    ns = {}
    exec(pre + src[src.index(start):src.index(end)], ns)
    return ns


# ---------------------------------------------------------------- phase_d_check: rules and the maps
def _K(rows):
    cols = ("period", "target", "weight", "cand", "ref", "mean_%", "lo_%", "hi_%", "better", "frac_better")
    return pd.DataFrame([dict(zip(cols, r)) for r in rows])


def _r(period, tgt, w, cand, ref, mean, hi, frac):
    return (period, tgt, w, cand, ref, mean, mean - 1, hi, "x", frac)


RULES = _slice("phase_d_check.py", "def row(", "# ------------------------------------------------------------------------------------------------ D2")


def test_rule_d2():
    clean, recent = RULES["rule_d2_clean"], RULES["rule_d2_recent"]
    ok = [_r("val", "y8", "timse", "mix4", "mix", -0.3, -0.05, 0.6), _r("test", "y8", "timse", "mix4", "mix", -0.2, -0.01, 0.4)]
    assert clean(_K(ok)) == (True, True)                                             # test has no block condition
    assert clean(_K([_r("val", "y8", "timse", "mix4", "mix", -0.3, 0.0, 0.9), ok[1]])) == (False, True)     # CI touches 0
    assert clean(_K([_r("val", "y8", "timse", "mix4", "mix", -0.3, -0.05, 0.59), ok[1]])) == (False, True)  # < 60 % of blocks
    assert clean(_K([ok[0], _r("test", "y8", "timse", "mix4", "mix", -0.2, 0.01, 1.0)])) == (True, False)
    assert clean(_K(ok[:1])) == (True, False)                                        # a missing row fails
    assert clean(_K([_r("val", "y0", "timse", "mix4", "mix", -0.3, -0.05, 0.6), ok[1]])) == (False, True)   # y8 only
    rec = [_r("recent", "y8", "timse", "mix4", "mix", 0.0, 0.5, 0.3), _r("recent", "y0", "timse", "mix4", "mix", 0.2, 0.9, 0.3),
           _r("recent", "y8", "v", "mix4", "mix", -0.1, 0.5, 0.5), _r("recent", "y8", "v2", "mix4", "mix", 0.1, 0.5, 0.5)]
    assert recent(_K(rec)) is True                                                   # mean <= 0 is enough there
    assert recent(_K([_r("recent", "y8", "timse", "mix4", "mix", 0.01, 0.5, 1.0)] + rec[1:])) is False
    assert recent(_K(rec[:3] + [_r("recent", "y8", "v2", "mix4", "mix", 0.21, 0.5, 0.5)])) is False
    assert recent(_K(rec[:3])) is False


def test_rule_d3():
    a, bc = RULES["rule_d3_test"], RULES["rule_d3_recent"]
    assert a(_K([_r("test", "y8", "timse", "qmap", "mix", -0.5, -0.1, 0.6)]), "qmap", "mix") is True
    assert a(_K([_r("test", "y8", "timse", "qmap", "mix", -0.5, 0.1, 0.9)]), "qmap", "mix") is False
    assert a(_K([_r("test", "y8", "timse", "qmap", "mix", -0.5, -0.1, 0.5)]), "qmap", "mix") is False
    assert a(_K([_r("val", "y8", "timse", "qmap", "mix", -0.5, -0.1, 0.9)]), "qmap", "mix") is False       # validation is in-sample
    assert a(_K([_r("test", "y8", "timse", "qmap", "mix", -0.5, -0.1, 0.9)]), "qmap_a", "mix") is False
    rec = [_r("recent", "y8", "timse", "qmap", "mix", -0.4, 0.3, 4 / 6), _r("recent", "y0", "timse", "qmap", "mix", 0.2, 0.9, 0.3),
           _r("recent", "y8", "v", "qmap", "mix", -0.1, 0.5, 0.5), _r("recent", "y8", "v2", "qmap", "mix", 0.1, 0.5, 0.5)]
    assert bc(_K(rec), "qmap", "mix") == (True, True)                                # (b) has no CI condition
    assert bc(_K([_r("recent", "y8", "timse", "qmap", "mix", -0.4, 0.3, 3 / 6)] + rec[1:]), "qmap", "mix") == (False, True)
    assert bc(_K([_r("recent", "y8", "timse", "qmap", "mix", 0.0, 0.3, 1.0)] + rec[1:]), "qmap", "mix") == (False, True)
    assert bc(_K(rec[:2] + [_r("recent", "y8", "v", "qmap", "mix", 0.3, 0.5, 0.5), rec[3]]), "qmap", "mix") == (True, False)


MAPS = _slice("phase_d_check.py", "def band_pairs", "def fit_alpha",
              "import numpy as np\nfrom swp.live import blend as BL\nQ_NODES = np.round(np.r_[0.01, np.arange(0.05, 0.951, 0.05), 0.99], 2)\n")
NODES = _slice("phase_d_check.py", "def nodes_map", "def row(")["nodes_map"]


def test_fit_qmap_matches_the_observed_distribution():
    rng = np.random.default_rng(1)
    Y = 450 + 90 * rng.gamma(2.0, 1.0, (4000, H)) - 120                              # skewed, like the speed
    P = 450 + 0.5 * (Y - 450) + 25 + rng.normal(0, 10, Y.shape)                      # shrunk and biased predictions
    Y[rng.random(Y.shape) < 0.1] = np.nan
    qm = MAPS["fit_qmap"](P, Y)
    assert len(qm["x"]) == len(qm["y"]) == 3 and all(len(x) == 21 for x in qm["x"])
    assert all((np.diff(x) > 0).all() and (np.diff(y) >= 0).all() for x, y in zip(qm["x"], qm["y"]))
    g = NODES(P, qm)
    ok = np.isfinite(Y)
    for q in (0.1, 0.5, 0.9):                                                        # mapped predictions ~ observed quantiles
        assert abs(np.quantile(g[ok], q) - np.quantile(Y[ok], q)) < 3.0
    assert abs(np.quantile(P[ok], 0.9) - np.quantile(Y[ok], 0.9)) > 20.0             # which the raw ones are far from


def test_partial_map_goes_from_identity_to_qmap():
    qm = {"x": [[400.0, 500.0, 600.0]] * 3, "y": [[380.0, 500.0, 680.0]] * 3}
    y = np.linspace(300, 800, H)
    assert np.allclose(NODES(y, MAPS["partial"](qm, [0.0, 0.0, 0.0])), y)
    assert np.allclose(NODES(y, MAPS["partial"](qm, [1.0, 1.0, 1.0])), NODES(y, qm))
    half = NODES(y, MAPS["partial"](qm, [0.5, 0.0, 1.0]))
    assert np.allclose(half[:24], (y[:24] + NODES(y, qm)[:24]) / 2) and np.allclose(half[24:48], y[24:48])
    assert np.allclose(half[48:], NODES(y, qm)[48:])


def test_nodes_map_is_monotone_continuous_and_slope_one_outside():
    qm = {"x": [[400.0, 500.0, 600.0]] * 3, "y": [[380.0, 500.0, 680.0], [400.0, 500.0, 600.0], [390.0, 520.0, 700.0]]}
    grid = np.repeat(np.linspace(200, 1000, 1601)[:, None], H, axis=1)
    g = NODES(grid, qm)
    assert (np.diff(g, axis=0) >= -1e-9).all() and np.abs(np.diff(g, axis=0)).max() < 1.0
    assert np.allclose(g[:, 30], grid[:, 30])                                        # identity nodes in band 2
    lead0 = dict(zip(grid[:, 0], g[:, 0]))
    assert lead0[400.0] == 380.0 and lead0[600.0] == 680.0 and np.isclose(lead0[450.0], 440.0)
    assert np.isclose(lead0[300.0], 280.0) and np.isclose(lead0[900.0], 980.0)
    assert np.allclose(NODES(grid[700], qm), g[700])                                 # (H,) like (N, H)


def test_gated_map_only_raises_and_only_with_the_detector():
    gated = _slice("phase_d_check.py", "def nodes_map", "def fit_beta",
                   "import numpy as np\nimport pandas as pd\nfrom swp.live import blend as BL\nCLIP = (200.0, 1500.0)\n"
                   "H = 72\nQ_NODES = ALPHAS = ()\n")["apply_gated"]
    qm = {"x": [[400.0, 500.0, 600.0]] * 3, "y": [[380.0, 500.0, 680.0]] * 3}       # lowers below 500, raises above
    y = np.repeat(np.linspace(300, 800, 51)[:, None], H, axis=1)
    full = NODES(y, qm)
    one, zero = np.ones_like(y), np.zeros_like(y)
    assert np.array_equal(gated(y, one, qm, [0.0, 0.0, 0.0]), y)                     # beta 0: the identity
    assert np.array_equal(gated(y, zero, qm, [2.0, 2.0, 2.0]), y)                    # the detector says no: the identity
    assert np.allclose(gated(y, one, qm, [1.0, 1.0, 1.0]), np.maximum(full, y))      # sure: the map, upwards only
    half = gated(y, 0.25 * one, qm, [2.0, 1.0, 8.0])
    assert np.allclose(half[:, :24], y[:, :24] + 0.5 * np.maximum(full - y, 0)[:, :24])
    assert np.allclose(half[:, 24:48], y[:, 24:48] + 0.25 * np.maximum(full - y, 0)[:, 24:48])
    assert np.allclose(half[:, 48:], np.maximum(full, y)[:, 48:])                    # beta * p capped at 1
    p = 0.5 * one
    p[3, 5] = np.nan
    g = gated(y, p, qm, [1.0, 1.0, 1.0])
    assert g[3, 5] == y[3, 5] and (g >= y).all()                                     # no p: unchanged; never below y
