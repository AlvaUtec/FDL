import numpy as np
import yaml

from swp.models.common import weights_for
from swp.runs import load_cfg


def test_mix_weights_interpolate_between_mse_and_timse():
    y = np.array([300.0, 500.0, np.nan, 800.0])
    wfn = lambda v: np.where(np.isfinite(v), v / 100.0, 0.0).astype(np.float32)  # noqa: E731
    w0 = weights_for(y, {"loss_weighting": "mix", "loss_mix": 0.0}, wfn)
    w1 = weights_for(y, {"loss_weighting": "mix", "loss_mix": 1.0}, wfn)
    wh = weights_for(y, {"loss_weighting": "mix", "loss_mix": 0.5}, wfn)
    assert np.allclose(w0, weights_for(y, {"loss_weighting": "none"}, wfn))
    assert np.allclose(w1, weights_for(y, {"loss_weighting": "timse"}, wfn))
    assert np.allclose(wh, 0.5 * w0 + 0.5 * w1) and wh[2] == 0


def test_models_file_overrides_only_given_keys(tmp_path):
    (tmp_path / "configs" / "tuned").mkdir(parents=True)
    yaml.safe_dump({"models": {"xgb": {"max_depth": 4}, "ridge": {"alphas": [1, 10]}}},
                   open(tmp_path / "configs" / "tuned" / "best.yaml", "w"))
    yaml.safe_dump({"run_name": "x", "models_file": "configs/tuned/best.yaml",
                    "models": {"xgb": {"max_depth": 7, "n_tasks": 8}, "ridge": {"alphas": [0.1]}}},
                   open(tmp_path / "configs" / "run.yaml", "w"))
    cfg = load_cfg(tmp_path / "configs" / "run.yaml")
    assert cfg["models"]["xgb"] == {"max_depth": 4, "n_tasks": 8}
    assert cfg["models"]["ridge"]["alphas"] == [1, 10]
