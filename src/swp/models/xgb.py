"""Direct multi-horizon gradient boosting (one XGBoost model per lead, residual target).

XGBoost handles NaN natively. device='cuda' uses the GPU when available.
Models are stored as <dir>/lead_XX.json so the 72 leads can be trained by parallel tasks.
"""
from pathlib import Path

import numpy as np
import xgboost as xgb


def device():
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


def fit_lead(X, r, w, Xv, rv, wv, params, dev):
    m, mv = np.isfinite(r) & (w > 0), np.isfinite(rv) & (wv > 0)
    dtr = xgb.QuantileDMatrix(X[m], r[m], weight=w[m])
    dva = xgb.QuantileDMatrix(Xv[mv], rv[mv], weight=wv[mv], ref=dtr)
    p = dict(params)
    n_est, es = p.pop("n_estimators"), p.pop("early_stopping_rounds")
    booster = xgb.train({**p, "objective": "reg:squarederror", "tree_method": "hist", "device": dev,
                         "eval_metric": "rmse"}, dtr, num_boost_round=n_est,
                        evals=[(dva, "val")], early_stopping_rounds=es, verbose_eval=False)
    return booster


class XGBForecaster:
    def __init__(self, model_dir, horizon_h=72):
        self.dir, self.H = Path(model_dir), horizon_h
        self.boosters = {}
        for k in range(1, horizon_h + 1):
            b = xgb.Booster()
            f = self.dir / f"lead_{k:02d}.json"
            b.load_model(f if f.exists() else f.with_suffix(".ubj"))      # .ubj: compact copy in the live bundle
            b.set_param({"device": "cpu", "nthread": 0})
            self.boosters[k] = b

    def predict(self, X, base):
        d = xgb.DMatrix(X)
        out = np.empty((len(X), self.H), np.float32)
        for k, b in self.boosters.items():
            try:
                n = int(b.attr("best_iteration")) + 1
            except (TypeError, ValueError):
                n = b.num_boosted_rounds()
            out[:, k - 1] = base + b.predict(d, iteration_range=(0, n))
        return out
