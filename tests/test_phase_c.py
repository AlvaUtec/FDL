"""Phase C (18 Nov, claude/metrica_oficial_fdl.md section 7): the rules C2 / C3 as code, the bundle sets of what may
pass them, the extra paired rows of x7b_gaps.py and the new mixed-loss configs."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "live" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


EB = _load("export_bundle")
DEC = _load("phase_c_decide")


# ---------------------------------------------------------------- rule C2
def _rule_c2():
    src = (ROOT / "scripts" / "live" / "phase_c_check.py").read_text()
    ns = {}
    exec("import pandas as pd\nHEAD_T, HEAD_W, ALT = 'y8', 'timse', (('y0', 'timse'), ('y8', 'v'), ('y8', 'v2'))\n" + src[src.index("def rule_c2"):src.index("def c2(")], ns)
    return ns["rule_c2"]


def _K(rows):
    cols = ("period", "target", "weight", "cand", "ref", "mean_%", "hi_%", "frac_better")
    return pd.DataFrame([dict(zip(cols, r)) for r in rows])


GOOD = [("recent", "y8", "timse", "mix_dino", "mix", -1.5, -0.3, 5 / 6), ("recent", "y0", "timse", "mix_dino", "mix", 0.2, 1.0, 0.5),
        ("recent", "y8", "v", "mix_dino", "mix", -0.5, 0.4, 0.5), ("recent", "y8", "v2", "mix_dino", "mix", 0.1, 0.9, 0.5)]


def test_rule_c2_needs_a_ci_below_zero_four_blocks_and_robustness():
    rule = _rule_c2()
    assert rule(_K(GOOD), "mix_dino") == (True, True)
    ci = list(GOOD)
    ci[0] = ("recent", "y8", "timse", "mix_dino", "mix", -1.5, 0.01, 5 / 6)         # the CI touches 0
    assert rule(_K(ci), "mix_dino") == (False, True)
    blocks = list(GOOD)
    blocks[0] = ("recent", "y8", "timse", "mix_dino", "mix", -1.5, -0.3, 3 / 6)     # only 3/6 blocks
    assert rule(_K(blocks), "mix_dino") == (False, True)
    four = list(GOOD)
    four[0] = ("recent", "y8", "timse", "mix_dino", "mix", -1.5, -0.3, 4 / 6)       # 4/6 is enough
    assert rule(_K(four), "mix_dino") == (True, True)
    rob = list(GOOD)
    rob[3] = ("recent", "y8", "v2", "mix_dino", "mix", 0.21, 0.9, 0.5)              # worse than +0.2 % with v^2
    assert rule(_K(rob), "mix_dino") == (True, False)
    assert rule(_K(GOOD[:3]), "mix_dino") == (True, False)                           # a missing row never passes
    assert rule(_K(GOOD), "mix_r25") == (False, False)                               # rows of another variant
    insample = [("test_insample",) + r[1:] for r in GOOD]                            # only 2025-07 -> counts
    assert rule(_K(insample), "mix_dino") == (False, False)
    vs_cur = [r[:4] + ("cur",) + r[5:] for r in GOOD]                                # only rows against the mix count
    assert rule(_K(vs_cur), "mix_dino") == (False, False)


# ---------------------------------------------------------------- rule C3 and the plan
def _summary(rows):
    return pd.DataFrame([{"leads": lead, "cand": f"{c}@{g}h", "ref": f"{r}@{g}h", "mean_rel": m, "ci_lo": m - 0.02,
                          "ci_hi": m + 0.02, "frac_blocks_better": f, "n_blocks": 16} for lead, c, r, g, m, f in rows])


def test_rule_c3_needs_both_gaps_on_all_leads():
    ok = [("1-72", "lag7_s8_mix", "lag7_s8", 6, -0.02, 0.75), ("1-72", "lag7_s8_mix", "lag7_s8", 12, -0.001, 0.625),
          ("1-72", "lag7_s8_mix", "lag7_s8", 24, 0.05, 0.2),                    # the 24 h gap is informative
          ("1-24", "lag7_s8_mix", "lag7_s8", 6, 0.03, 0.1),                     # leads 1-24 are informative
          ("1-72", "lag7_s8_mix", "cand_s8_mix", 6, 0.5, 0.0)]                  # rows against the candidate do not count
    assert DEC.rule_c3(_summary(ok))[0] is True
    one = list(ok)
    one[1] = ("1-72", "lag7_s8_mix", "lag7_s8", 12, 0.001, 0.75)                # 12 h gap: mean > 0
    assert DEC.rule_c3(_summary(one))[0] is False
    frac = list(ok)
    frac[0] = ("1-72", "lag7_s8_mix", "lag7_s8", 6, -0.02, 9 / 16)              # fewer than 60 % of blocks
    assert DEC.rule_c3(_summary(frac))[0] is False
    assert DEC.rule_c3(_summary(ok[:1]))[0] is False                            # the 12 h row is missing
    assert DEC.rule_c3(pd.DataFrame())[0] is False                              # no file
    only24 = [("1-24", "lag7_s8_mix", "lag7_s8", 6, -0.1, 1.0), ("1-24", "lag7_s8_mix", "lag7_s8", 12, -0.1, 1.0)]
    assert DEC.rule_c3(_summary(only24))[0] is False


def test_image_order_and_bundle_plan():
    V = {"mix_dino": {"pass": False}, "mix_r25": {"pass": True}, "mix_r16": {"pass": True}}
    assert DEC.choose_image(V)[0] == "mix_r25"                                   # C4.3 only when C2 (DINO) fails
    V["mix_dino"]["pass"] = True
    assert DEC.choose_image(V)[0] == "mix_dino"                                  # C2 first
    assert DEC.choose_image({}) is None and DEC.choose_image({"mix_dino": {"pass": False, "missing": True}}) is None
    assert DEC.plan(None, False) == (None, None)                                 # nothing passes: the mix of B stays
    assert DEC.plan(None, True) == ("s8avg_r26_mix_lag7", "candidate_v5avg_r26_mix_lag7")
    assert DEC.plan(("mix_dino", "r25_dino", "dino"), False) == ("s8avg_r25_dino_mix", "candidate_v5avg_r26_mix_dino")
    assert DEC.plan(("mix_dino", "r25_dino", "dino"), True) == ("s8avg_r25_dino_mix_lag7", "candidate_v5avg_r26_mix_dino_lag7")
    for img in (None,) + DEC.IMG_ORDER:
        for lag7 in (False, True):
            st, _ = DEC.plan(img, lag7)
            assert st is None or st in EB.SETS, st                               # every plan is an existing bundle set


# ---------------------------------------------------------------- bundle sets
LAG7 = {"w_ensemble": [0.8, 0.75, 0.6], "lambda": [0.5, 0.25, 0.0], "ensemble": "v4h_lag7_s8"}
LAG7M = {"w_ensemble": [0.75, 0.7, 0.6], "lambda": [0.75, 1.0, 1.0], "ensemble": "v4h_lag7_s8_mix"}
WA = {"cand_s8_mix": {"w_ensemble": [0.8, 0.55, 0.5], "lambda": [0.75, 1.0, 1.0], "ensemble": "v4h_s8_mix"},
      "lag7_s8": LAG7, "lag7_s8_mix": LAG7M}
WB = {"cand_s8_mix": {"w_ensemble": [0.85, 0.6, 0.5], "lambda": [0.75, 1.0, 1.0], "ensemble": "v4oh_s8_mix"}, "lag7_s8": LAG7}


@pytest.mark.parametrize("tag,img", [("r26", "x3h_kmunet_s8_r26_mix"), ("r25_dino", "x3h_kmunet_dino_s8_r25_mix"),
                                     ("r25", "x3h_kmunet_s8_r25_mix"), ("r16", "x3h_kmunet_s8_mix")])
@pytest.mark.parametrize("lag7", [False, True])
def test_phase_c_sets_change_only_the_image_run_and_the_gap_system(tag, img, lag7):
    s = EB.build_systems(f"s8avg_{tag}_mix" + ("_lag7" if lag7 else ""), False, WA, WB)
    assert set(s) == {"cand", "lag7"}
    m = s["cand"]["members"]
    assert [x["ensemble"] for x in m] == ["v4h_s8_mix", "v4oh_s8_mix"]
    assert all(x["image_ridge"] == img == x["regime"] for x in m)
    assert m[0]["w_ensemble"] == [0.8, 0.55, 0.5] and m[1]["w_ensemble"] == [0.85, 0.6, 0.5]      # the weights of the mix
    assert all(x["lambda"] == [0.75, 1.0, 1.0] for x in m)
    if lag7:
        assert s["lag7"] == {"ensemble": "v4h_lag7_s8_mix", "image_ridge": "x3h_kmunet_lag7_s8_mix",
                             "regime": "x3h_kmunet_lag7_s8_mix", "w_ensemble": [0.75, 0.7, 0.6], "lambda": [0.75, 1.0, 1.0]}
    else:
        assert s["lag7"]["ensemble"] == "v4h_lag7_s8" and s["lag7"]["lambda"] == [0.5, 0.25, 0.0]
    for x in m + [s["lag7"]]:
        for f in ("ensemble", "image_ridge", "regime"):
            assert (ROOT / "configs" / f"trained_{x[f]}.yaml").exists(), x[f]


def test_adopted_mix_set_is_exactly_as_exported_on_18_nov():
    assert json.dumps(EB.SETS["s8avg_r26_mix"], sort_keys=True) == json.dumps(
        {"rules": {"ace_status_max": 8}, "weights_key": "{}_s8", "weights_keys": {"cand": "cand_s8_mix"},
         "average": "s8omni_r26_mix",
         "runs": {**EB.S8_RUNS, "v4h_insitu": "v4h_s8_mix", "x3h_kmunet": "x3h_kmunet_s8_r26_mix"}}, sort_keys=True)
    s = EB.build_systems("s8avg_r26_mix", False, {k: v for k, v in WA.items() if k != "lag7_s8_mix"}, WB)
    assert s["lag7"]["ensemble"] == "v4h_lag7_s8" and s["cand"]["members"][1]["ensemble"] == "v4oh_s8_mix"


def test_lag7_set_needs_the_retrained_weights():
    with pytest.raises(SystemExit):
        EB.build_systems("s8avg_r26_mix_lag7", False, {k: v for k, v in WA.items() if k != "lag7_s8_mix"}, WB)


def test_dino_set_is_detected_as_a_dino_bundle():
    from swp.runs import load_cfg
    tuned = ROOT / "configs" / "tuned" / "v1_mse_best.yaml"
    tuned.parent.mkdir(exist_ok=True)
    made = not tuned.exists()
    if made:
        tuned.write_text("models: {}\n")
    try:
        cfg = load_cfg(ROOT / "configs" / "trained_x3h_kmunet_dino_s8_r25_mix.yaml")
        assert any(str(e.get("prefix", "")).startswith("dino") for e in cfg["aia"]["extra"])   # export copies dino/
        for run in ("x3h_kmunet_dino_s8_r25", "v4h_lag7_s8", "x3h_kmunet_lag7_s8", "x3h_kmunet_s8_r25"):
            a = load_cfg(ROOT / "configs" / f"trained_{run}.yaml")
            b = load_cfg(ROOT / "configs" / f"trained_{run}_mix.yaml")
            assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"run_name", "loss_weighting", "loss_mix"}
            assert b["run_name"] == f"{run}_mix" and b["loss_weighting"] == "mix" and b["loss_mix"] == 0.5
    finally:
        if made:
            tuned.unlink()


# ---------------------------------------------------------------- x7b_gaps.compare and the baselines
def test_x7b_compare_adds_the_extra_pairs_at_the_same_gap():
    pytest.importorskip("xgboost")
    X7 = _load("x7b_gaps")
    assert X7.SYSTEMS["lag7_s8_mix"] == {"a": "v4h_lag7_s8_mix", "b": "x3h_kmunet_lag7_s8_mix", "regime": "x3h_kmunet_lag7_s8_mix"}
    rng = np.random.default_rng(0)
    t0 = pd.date_range("2021-04-01", periods=1100, freq="6h", tz="UTC")
    Y = rng.uniform(300, 800, (1100, 72))
    P = {("cand_s8_mix", 6): Y + rng.normal(20, 60, Y.shape), ("lag7_s8", 6): Y + rng.normal(40, 55, Y.shape),
         ("lag7_s8_mix", 6): Y + rng.normal(15, 55, Y.shape), ("lag7_s8", 12): Y + rng.normal(40, 65, Y.shape),
         ("lag7_s8_mix", 12): Y + rng.normal(15, 65, Y.shape)}
    rows, tim = X7.compare(P, Y, t0, "cand_s8_mix", [("lag7_s8_mix", "lag7_s8")], col="SCORE", n_boot=200)
    df = pd.DataFrame(rows)
    assert len(tim) == 2 * len(P) and set(df.metric) == {"SCORE"}
    for g in (6, 12):
        r = df[(df.leads == "1-72") & (df.cand == f"lag7_s8_mix@{g}h") & (df.ref == f"lag7_s8@{g}h")]
        assert len(r) == 1 and r.mean_rel.iloc[0] < 0                            # less bias, same noise: better
    assert not len(df[(df.cand == "lag7_s8@6h") & (df.ref == "lag7_s8_mix@6h")])   # only the pairs asked for
    assert len(df[(df.cand == "lag7_s8_mix@6h") & (df.ref == "cand_s8_mix@6h")]) == 2    # the reference rows stay
    ok, used = DEC.rule_c3(df)
    assert ok and [u["gap_h"] for u in used] == [6, 12]
    base, _ = X7.compare(P, Y, t0, "cand_s8_mix", (), col="SCORE", n_boot=200)   # without --pairs: as before
    assert len(base) == len(rows) - 4


def test_recurrence_is_the_speed_27_days_before_each_target_hour():
    pytest.importorskip("xgboost")
    PC = _load("phase_c_check")
    idx = pd.date_range("2024-01-01", periods=24 * 60, freq="1h", tz="UTC")
    v = pd.Series(np.arange(len(idx), dtype=float), index=idx)
    T = pd.DatetimeIndex([idx[24 * 40], idx[24 * 10]])
    R = PC.recurrence27(v, T)
    assert R.shape == (2, 72)
    assert R[0, 0] == 24 * 40 + 1 - 24 * 27 and R[0, 71] == 24 * 40 + 72 - 24 * 27
    assert np.isnan(R[1]).all()                                                  # before the start of the series


# ---------------------------------------------------------------- second chain: DINO with the r26 training period, extras
def test_dino26_goes_first_and_has_its_bundle_set():
    V = {"mix_dino26": {"pass": True}, "mix_dino": {"pass": True}, "mix_r25": {"pass": True}}
    img = DEC.choose_image(V)
    assert img[0] == "mix_dino26"
    assert DEC.plan(img, False) == ("s8avg_r26_dino_mix", "candidate_v5avg_r26_mix_dino26")
    assert DEC.plan(img, True) == ("s8avg_r26_dino_mix_lag7", "candidate_v5avg_r26_mix_dino26_lag7")
    V["mix_dino26"] = {"pass": False}
    assert DEC.choose_image(V)[0] == "mix_dino"                                   # then the DINO run of C2
    s = EB.build_systems("s8avg_r26_dino_mix", False, WA, WB)
    assert all(m["image_ridge"] == "x3h_kmunet_dino_s8_r26_mix" == m["regime"] for m in s["cand"]["members"])
    assert [m["ensemble"] for m in s["cand"]["members"]] == ["v4h_s8_mix", "v4oh_s8_mix"]


def test_dino26_config_is_the_r26_mix_run_plus_the_dino_table():
    from swp.runs import load_cfg
    tuned = ROOT / "configs" / "tuned" / "v1_mse_best.yaml"
    tuned.parent.mkdir(exist_ok=True)
    made = not tuned.exists()
    if made:
        tuned.write_text("models: {}\n")
    try:
        a = load_cfg(ROOT / "configs" / "trained_x3h_kmunet_dino_s8_r26_mix.yaml")
        b = load_cfg(ROOT / "configs" / "trained_x3h_kmunet_s8_r26_mix.yaml")
        d = load_cfg(ROOT / "configs" / "trained_x3h_kmunet_dino_s8_r25_mix.yaml")
        assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"run_name", "aia"}
        assert {k: v for k, v in a["aia"].items() if k != "extra"} == b["aia"] and a["aia"] == d["aia"]
        assert a["splits"] == b["splits"] and a["loss_weighting"] == "mix" and a["loss_mix"] == 0.5
    finally:
        if made:
            tuned.unlink()


def test_extra_rule_and_helpers():
    pytest.importorskip("xgboost")
    PX = _load("phase_c_extra")
    W = PX.simplex(4, 0.1)
    assert len(W) == 286 and all(abs(w.sum() - 1) < 1e-9 for w in W)
    mix = np.full((2, 72), 500.0)
    rec = np.full((2, 72), 300.0)
    rec[0, :10] = np.nan
    y = PX.with_rec(mix, rec, [0.1, 0.2, 0.0])
    assert (y[0, :10] == 500).all() and np.allclose(y[1, :24], 480) and np.allclose(y[:, 24:48], 460) and (y[:, 48:] == 500).all()
    ht, hw, at = PX.PC.HEAD_T, PX.PC.HEAD_W, PX.PC.ALT[0][0]        # M3: the rule rows follow the headline (y0, pct)
    cols = ("period", "target", "weight", "cand", "ref", "mean_%", "hi_%", "frac_better")
    good = [("val", ht, hw, "rec", "mix", -0.8, -0.2, 0.7), ("test", ht, hw, "rec", "mix", -0.5, 0.2, 0.5),
            ("recent", ht, hw, "rec", "mix", -1.2, 0.5, 0.5), ("recent", at, hw, "rec", "mix", 0.0, 0.5, 0.5)]
    K = pd.DataFrame([dict(zip(cols, r)) for r in good])
    assert PX.live_rule(K, "rec") == (True, True, True, True)
    small = list(good)
    small[2] = ("recent", ht, hw, "rec", "mix", -0.9, 0.5, 0.5)            # less than 1 % on 2025-07 ->
    assert PX.live_rule(pd.DataFrame([dict(zip(cols, r)) for r in small]), "rec") == (True, True, False, True)
    assert PX.live_rule(K, "stack") == (False, False, False, False)               # no rows: never passes
