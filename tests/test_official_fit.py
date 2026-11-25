"""18 Nov (B3): the official Benchlab score as the metric that chooses blend weights / regime lambda
(swp.live.blend.fit_* metric="official"), the SCORE column of paired.block_table, the mixed-loss bundle set
and the decision rules of scripts/live/mix_check.py."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from swp.eval import metrics as M
from swp.eval.paired import block_table, paired, verdict
from swp.live import blend as BL

ROOT = Path(__file__).resolve().parents[1]


def _data(n=1100, H=72, seed=0, missing=0.1):
    rng = np.random.default_rng(seed)
    t0 = pd.date_range("2018-01-01", periods=n, freq="6h", tz="UTC")
    Y = rng.uniform(300, 800, (n, H))
    full = Y.copy()
    Y[rng.random(Y.shape) < missing] = np.nan
    A = full + rng.normal(45, 60, Y.shape)               # TIMSE-style: biased upwards
    B = full + rng.normal(-5, 75, Y.shape)               # unbiased, noisier
    return t0, Y, A, B


def test_block_table_score_is_the_official_score_on_common_pairs():
    t0, Y, A, B = _data()
    B[5:9, 3] = np.nan                                    # a missing prediction drops the pair for every model
    tab = block_table(Y, {"A": A, "B": B}, t0)
    assert "SCORE" in tab.columns and {"TIMSE", "RMSE", "bias", "n_t0", "n_pairs"} <= set(tab.columns)
    Yc = np.where(np.isfinite(A) & np.isfinite(B), Y, np.nan)
    for name, P in (("A", A), ("B", B)):
        ref = M.official_blocks(Yc, P, t0)
        got = tab[tab.model == name].set_index("block").SCORE
        assert np.allclose(got.loc[ref.index].to_numpy(), ref.score.to_numpy())
    res = paired(tab, "B", "A", metric="SCORE")
    assert res["metric"] == "SCORE" and "SCORE_cand" in res and verdict(res) in ("better", "worse", "tie")


def test_block_table_score_other_weights_and_empty_lead():
    t0, Y, A, B = _data(n=500)
    Y[:, 7] = np.nan                                      # a lead without any pair is skipped, not NaN
    tab = block_table(Y, {"A": A}, t0, score_weight="v2")
    ref = M.official_blocks(Y, A, t0, weight="v2")
    assert np.allclose(tab.set_index("block").SCORE.loc[ref.index].to_numpy(), ref.score.to_numpy())
    assert np.isfinite(tab.SCORE).all()


def test_timse_columns_unchanged_by_the_score_column():
    t0, Y, A, B = _data(n=500)
    tab = block_table(Y, {"A": A, "B": B}, t0)
    ok = np.isfinite(Y) & np.isfinite(A) & np.isfinite(B)
    b = M.block_index(t0)
    i = int(tab.block.iloc[0])
    m = (b == i)[:, None] & ok
    assert np.isclose(tab[(tab.block == i) & (tab.model == "A")].TIMSE.iloc[0], M.timse(Y[m], A[m]))


def test_fit_weights_and_lambda_official_match_brute_force():
    t0, Y, A, B = _data()
    w = BL.fit_weights(A, B, Y, t0, metric="official")
    ws = np.round(np.arange(0, 1 + 1e-9, 0.05), 4)
    for (lo, hi), got in zip(BL.BANDS, w):
        sl = slice(lo - 1, hi)
        sc = [M.official_blocks(Y[:, sl], x * A[:, sl] + (1 - x) * B[:, sl], t0).score.mean() for x in ws]
        assert np.isclose(got, ws[int(np.argmin(sc))])
    bl = BL.blend(A, B, BL.per_lead(w))
    p = np.full(Y.shape, 0.3)
    e = np.nan_to_num(Y, nan=450.0) + 20.0
    lam = BL.fit_lambda(bl, p, e, Y, t0, metric="official")
    for (lo, hi), got in zip(BL.BANDS, lam):
        sl = slice(lo - 1, hi)
        sc = [M.official_blocks(Y[:, sl], bl[:, sl] + x * p[:, sl] * (e[:, sl] - bl[:, sl]), t0).score.mean()
              for x in (0.0, 0.25, 0.5, 0.75, 1.0)]
        assert np.isclose(got, (0.0, 0.25, 0.5, 0.75, 1.0)[int(np.argmin(sc))])


def test_fit_default_metric_is_timse_as_before():
    t0, Y, A, B = _data(n=700)
    ws = np.round(np.arange(0, 1 + 1e-9, 0.05), 4)
    w = BL.fit_weights(A, B, Y, t0)
    assert w == BL.fit_weights(A, B, Y, t0, metric="timse")
    sl = slice(0, 24)
    old = BL.timse90(Y[:, sl], {f"{x:.4f}": x * A[:, sl] + (1 - x) * B[:, sl] for x in ws}, t0)
    assert np.isclose(w[0], float(old.idxmin()))
    with pytest.raises(ValueError):
        BL.fit_weights(A, B, Y, t0, metric="rmse")


def test_official_metric_is_less_tolerant_of_upward_bias_than_timse():
    """A constant upward shift helps TIMSE (fast wind weighs most) more than the official score (half plain RMSE)."""
    rng = np.random.default_rng(3)
    t0 = pd.date_range("2018-01-01", periods=1100, freq="6h", tz="UTC")
    Y = 420 + 300 * rng.random((1100, 72)) ** 4           # mostly slow wind, a fast tail
    P = Y.mean() + 0.3 * (Y - Y.mean()) + rng.normal(0, 30, Y.shape)      # regression to the mean
    shifts = (0.0, 20.0, 40.0, 60.0, 80.0)
    tab = block_table(Y, {f"{s:.0f}": P + s for s in shifts}, t0)
    best = tab.groupby("model")[["TIMSE", "SCORE"]].mean().astype(float)
    assert float(best.SCORE.idxmin()) <= float(best.TIMSE.idxmin())
    assert float(best.TIMSE.idxmin()) > 0                 # TIMSE does prefer a shifted forecast here


# ---------------------------------------------------------------- bundle set
spec = importlib.util.spec_from_file_location("export_bundle", ROOT / "scripts" / "live" / "export_bundle.py")
EB = importlib.util.module_from_spec(spec)
spec.loader.exec_module(EB)
LAG7 = {"w_ensemble": [0.7, 0.6, 0.5], "lambda": [0.5, 0.75, 1.0], "ensemble": "v4h_lag7_s8"}
WA = {"cand_s8_mix": {"w_ensemble": [0.8, 0.6, 0.5], "lambda": [0.5, 0.75, 1.0], "ensemble": "v4h_s8_mix",
                      "image_ridge": "x3h_kmunet_s8_mix", "regime": "x3h_kmunet_s8_mix"}, "lag7_s8": LAG7}
WB = {"cand_s8_mix": {"w_ensemble": [0.9, 0.7, 0.6], "lambda": [0.25, 0.5, 1.0], "ensemble": "v4oh_s8_mix",
                      "image_ridge": "x3h_kmunet_s8_mix", "regime": "x3h_kmunet_s8_mix"}, "lag7_s8": LAG7}


@pytest.mark.parametrize("suf", ["mix", "mix25"])
def test_mix_set_uses_the_mixed_loss_runs_and_official_weights(suf):
    A = {k.replace("_mix", f"_{suf}"): {**v, "ensemble": v["ensemble"].replace("_mix", f"_{suf}")} for k, v in WA.items()}
    B = {k.replace("_mix", f"_{suf}"): {**v, "ensemble": v["ensemble"].replace("_mix", f"_{suf}")} for k, v in WB.items()}
    s = EB.build_systems(f"s8avg_r26_{suf}", False, A, B)
    assert set(s) == {"cand", "lag7"}
    m = s["cand"]["members"]
    assert [x["ensemble"] for x in m] == [f"v4h_s8_{suf}", f"v4oh_s8_{suf}"]
    assert all(x["image_ridge"] == f"x3h_kmunet_s8_r26_{suf}" == x["regime"] for x in m)
    assert m[0]["w_ensemble"] == [0.8, 0.6, 0.5] and m[1]["lambda"] == [0.25, 0.5, 1.0]
    assert s["cand"]["ensemble"] == f"v4h_s8_{suf}" and s["cand"]["w_ensemble"] == [0.8, 0.6, 0.5]
    assert s["lag7"]["ensemble"] == "v4h_lag7_s8" and s["lag7"]["image_ridge"] == "x3h_kmunet_lag7_s8"   # not retrained
    assert s["lag7"]["lambda"] == [0.5, 0.75, 1.0]                                                        # new weights
    for x in m:
        for f in ("ensemble", "image_ridge", "regime"):
            assert (ROOT / "configs" / f"trained_{x[f]}.yaml").exists(), x[f]


def test_mix_set_needs_its_own_weights_key():
    old = {"cand_s8": {"w_ensemble": [0.85, 0.6, 0.55], "lambda": [0.75, 1.0, 1.0], "ensemble": "v4h_s8"}, "lag7_s8": LAG7}
    with pytest.raises(SystemExit):
        EB.build_systems("s8avg_r26_mix", False, old, WB)        # the deployed TIMSE weights are not accepted
    with pytest.raises(AssertionError):
        EB.build_systems("s8avg_r26_mix", False, WB, WB)         # member A must be the v4h_s8_mix ensemble


def test_existing_sets_are_unchanged():
    W8 = {"cand_s8": {"w_ensemble": [0.85, 0.6, 0.55], "lambda": [0.75, 1.0, 1.0], "ensemble": "v4h_s8"}, "lag7_s8": LAG7}
    W8B = dict(W8, cand_s8={"w_ensemble": [0.9, 0.65, 0.55], "lambda": [0.5, 1.0, 1.0], "ensemble": "v4oh_s8"})
    s = EB.build_systems("s8avg_r26", False, W8, W8B)
    m = s["cand"]["members"]
    assert [x["ensemble"] for x in m] == ["v4h_s8", "v4oh_s8"] and m[0]["w_ensemble"] == [0.85, 0.6, 0.55]
    assert all(x["image_ridge"] == "x3h_kmunet_s8_r26" for x in m)


def test_mixed_loss_configs_differ_only_in_name_and_loss():
    from swp.runs import load_cfg
    (ROOT / "configs" / "tuned").mkdir(exist_ok=True)
    tuned = ROOT / "configs" / "tuned" / "v1_mse_best.yaml"
    made = not tuned.exists()
    if made:                                              # models_file only exists on Engaging
        tuned.write_text("models: {}\n")
    try:
        for run in ("v4h_s8", "v4oh_s8", "x3h_kmunet_s8", "x3h_kmunet_s8_r26"):
            a = load_cfg(ROOT / "configs" / f"trained_{run}.yaml")
            for suf, lam in (("mix", 0.5), ("mix25", 0.25)):
                b = load_cfg(ROOT / "configs" / f"trained_{run}_{suf}.yaml")
                assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"run_name", "loss_weighting", "loss_mix"}
                assert b["run_name"] == f"{run}_{suf}" and b["loss_weighting"] == "mix" and b["loss_mix"] == lam
    finally:
        if made:
            tuned.unlink()


# ---------------------------------------------------------------- decision rules of mix_check.py
def _rules():
    src = (ROOT / "scripts" / "live" / "mix_check.py").read_text()
    ns = {}
    exec("import pandas as pd\nHEAD_T, HEAD_W, ALT = 'y8', 'timse', (('y0', 'timse'), ('y8', 'v'), ('y8', 'v2'))\n" + src[src.index("def rule_b3"):src.index("def main")], ns)
    return ns


def _K(rows):
    return pd.DataFrame([dict(zip(("period", "target", "weight", "cand", "ref", "mean_%", "hi_%", "frac_better"), r))
                         for r in rows])


def test_rule_b3_needs_validation_recent_and_robustness():
    ns = _rules()
    good = [("val", "y8", "timse", "mix", "cur", -2.0, -1.0, 0.9), ("recent", "y8", "timse", "mix", "cur", -1.0, 0.5, 4 / 6),
            ("recent", "y0", "timse", "mix", "cur", 0.2, 1.0, 0.5), ("recent", "y8", "v", "mix", "cur", -0.5, 0.1, 0.6),
            ("recent", "y8", "v2", "mix", "cur", 0.1, 0.9, 0.5)]
    assert ns["rule_b3"](_K(good), "mix") == (True, True, True)
    three = list(good)
    three[1] = ("recent", "y8", "timse", "mix", "cur", -1.0, 0.5, 3 / 6)          # only 3/6 blocks
    assert ns["rule_b3"](_K(three), "mix") == (True, False, True)
    worse_y0 = list(good)
    worse_y0[2] = ("recent", "y0", "timse", "mix", "cur", 0.21, 1.0, 0.5)         # worse than +0.2 % with y0
    assert ns["rule_b3"](_K(worse_y0), "mix") == (True, True, False)
    val_worse = list(good)
    val_worse[0] = ("val", "y8", "timse", "mix", "cur", 0.1, 0.5, 0.4)
    assert ns["rule_b3"](_K(val_worse), "mix") == (False, True, True)
    val_ci = list(good)
    val_ci[0] = ("val", "y8", "timse", "mix", "cur", -2.0, 0.1, 0.9)               # CI touches 0 on validation
    assert ns["rule_b3"](_K(val_ci), "mix") == (False, True, True)
    val_blocks = list(good)
    val_blocks[0] = ("val", "y8", "timse", "mix", "cur", -2.0, -1.0, 0.55)          # fewer than 60 % of blocks
    assert ns["rule_b3"](_K(val_blocks), "mix") == (False, True, True)
    assert ns["rule_b3"](_K(good[:2]), "mix") == (True, True, False)               # a missing row never passes
    assert ns["rule_b3"](_K(good), "ow") == (False, False, False)


def test_rule_calib_is_route_a_rule_on_mix():
    ns = _rules()
    good = [("test", "y8", "timse", "mix+calib", "mix", -1.0, -0.2, 0.7), ("recent", "y8", "timse", "mix+calib", "mix", -0.5, 0.3, 5 / 6),
            ("recent", "y0", "timse", "mix+calib", "mix", 0.0, 0.5, 0.5), ("recent", "y8", "v", "mix+calib", "mix", 0.1, 0.5, 0.5),
            ("recent", "y8", "v2", "mix+calib", "mix", -0.3, 0.5, 0.5)]
    assert ns["rule_calib"](_K(good)) == (True, True, True)
    ci = list(good)
    ci[0] = ("test", "y8", "timse", "mix+calib", "mix", -1.0, 0.1, 0.7)           # CI touches 0 on test
    assert ns["rule_calib"](_K(ci)) == (False, True, True)
    vs_cur = [(p, t, w, c, "cur", m, h, f) for p, t, w, c, _, m, h, f in good]    # rows vs cur do not count
    assert ns["rule_calib"](_K(vs_cur)) == (False, False, False)
