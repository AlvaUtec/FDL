"""Shared helpers for the trained models."""
import numpy as np

from ..eval.metrics import timse_weights


class TimseWeight:
    """Maps an observed speed to its TIMSE weight (hypothesis: w ~ -ln P(V >= v)),
    estimated from the training distribution and stored as a 1-D lookup table."""

    def __init__(self, grid_v=None, grid_w=None, floor=0.05):
        self.grid_v, self.grid_w, self.floor = grid_v, grid_w, floor

    def fit(self, y):
        y = np.asarray(y, float).ravel()
        y = y[np.isfinite(y)]
        w = timse_weights(y)
        q = np.linspace(0, 1, 2001)
        o = np.argsort(y)
        idx = np.minimum((q * (len(y) - 1)).astype(int), len(y) - 1)
        self.grid_v, self.grid_w = y[o][idx], w[o][idx]
        return self

    def __call__(self, y):
        w = np.interp(y, self.grid_v, self.grid_w)
        return np.where(np.isfinite(y), np.maximum(w, self.floor), 0.0).astype(np.float32)

    def to_dict(self):
        return {"grid_v": self.grid_v.tolist(), "grid_w": self.grid_w.tolist(), "floor": self.floor}

    @classmethod
    def from_dict(cls, d):
        return cls(np.array(d["grid_v"]), np.array(d["grid_w"]), d["floor"])


def weights_for(y, cfg, wfn):
    """Per-element loss weights for targets y (NaN -> 0).

    loss_weighting: timse -> TIMSE weight w(y) (mean ~1 over the training distribution)
                    none  -> 1 (plain MSE)
                    mix   -> (1 - loss_mix) + loss_mix * w(y), loss_mix in [0, 1]
    """
    mode = cfg.get("loss_weighting", "timse")
    ok = np.isfinite(y)
    if mode == "timse":
        return wfn(y)
    if mode == "none":
        return ok.astype(np.float32)
    if mode == "mix":
        lam = float(cfg["loss_mix"])
        assert 0.0 <= lam <= 1.0, "loss_mix must be in [0, 1]"
        return np.where(ok, (1.0 - lam) + lam * wfn(y), 0.0).astype(np.float32)
    raise ValueError(f"unknown loss_weighting: {mode}")


def weighted_mse(y, p, w):
    m = np.isfinite(y) & np.isfinite(p) & (w > 0)
    return float(np.sum(w[m] * (p[m] - y[m]) ** 2) / max(np.sum(w[m]), 1e-9))
