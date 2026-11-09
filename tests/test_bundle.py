"""export_bundle.build_systems (27 Oct): the s8 set must point to the *_s8 runs and take x7b's weights."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("export_bundle", ROOT / "scripts" / "live" / "export_bundle.py")
EB = importlib.util.module_from_spec(spec)
spec.loader.exec_module(EB)

W8 = {"cand_s8": {"w_ensemble": [0.85, 0.6, 0.55], "lambda": [0.75, 1.0, 1.0], "ensemble": "v4h_s8"},
      "lag7_s8": {"w_ensemble": [0.7, 0.6, 0.5], "lambda": [0.75, 1.0, 1.0], "ensemble": "v4h_lag7_s8"},
      "lag13_s8": {"w_ensemble": [0.65, 0.55, 0.5], "lambda": [1.0, 1.0, 1.0], "ensemble": "v4h_lag13_s8"}}


def test_s8_systems_use_s8_runs_and_weights():
    s = EB.build_systems("s8", True, W8)
    assert s["cand"]["ensemble"] == "v4h_s8" and s["cand"]["image_ridge"] == "x3h_kmunet_s8"
    assert s["cand"]["regime"] == "x3h_kmunet_s8" and s["cand"]["w_ensemble"] == [0.85, 0.6, 0.55]
    assert s["lag7"]["ensemble"] == "v4h_lag7_s8" and s["lag13"]["lambda"] == [1.0, 1.0, 1.0]
    for v in s.values():                                   # every run has a config in the repo
        for f in ("ensemble", "image_ridge", "regime"):
            assert (ROOT / "configs" / f"trained_{v[f]}.yaml").exists(), v[f]


def test_s8_needs_weights_and_s0_is_unchanged():
    with pytest.raises(SystemExit):
        EB.build_systems("s8", True, {})
    s0 = EB.build_systems("s0", False, {})
    assert set(s0) == {"cand", "lag7"} and s0["cand"]["ensemble"] == "v4h_insitu"
    assert s0["cand"]["w_ensemble"] == [0.80, 0.55, 0.50]


def test_s8avg_cand_is_the_mean_of_s8_and_omni():
    WB = dict(W8, cand_s8={"w_ensemble": [0.9, 0.65, 0.55], "lambda": [0.5, 1.0, 1.0], "ensemble": "v4oh_s8"})
    with pytest.raises(SystemExit):
        EB.build_systems("s8avg", False, W8)                 # the second member's weights are required
    s = EB.build_systems("s8avg", False, W8, WB)
    assert set(s) == {"cand", "lag7"}                        # no lag13: the ZIP limit
    m = s["cand"]["members"]
    assert [x["ensemble"] for x in m] == ["v4h_s8", "v4oh_s8"] and m[1]["w_ensemble"] == [0.9, 0.65, 0.55]
    assert all(x["image_ridge"] == "x3h_kmunet_s8" == x["regime"] for x in m)
    assert s["cand"]["ensemble"] == "v4h_s8" and s["cand"]["w_ensemble"] == [0.85, 0.6, 0.55]   # top level = A
    r = EB.build_systems("s8avg_r25", False, W8, WB)
    assert all(x["image_ridge"] == "x3h_kmunet_s8_r25" for x in r["cand"]["members"])
    assert r["lag7"]["image_ridge"] == "x3h_kmunet_lag7_s8"
    r6 = EB.build_systems("s8avg_r26", False, W8, WB)
    assert all(x["image_ridge"] == "x3h_kmunet_s8_r26" == x["regime"] for x in r6["cand"]["members"])
    for x in m + r["cand"]["members"] + r6["cand"]["members"]:
        for f in ("ensemble", "image_ridge"):
            assert (ROOT / "configs" / f"trained_{x[f]}.yaml").exists(), x[f]


def test_s8omni_uses_the_omni_ensemble():
    W = dict(W8, cand_s8={**W8["cand_s8"], "ensemble": "v4oh_s8"})
    s = EB.build_systems("s8omni", True, W)
    assert s["cand"]["ensemble"] == "v4oh_s8" and s["cand"]["image_ridge"] == "x3h_kmunet_s8"
    assert s["lag7"]["ensemble"] == "v4h_lag7_s8"
    assert (ROOT / "configs" / "trained_v4oh_s8.yaml").exists()
