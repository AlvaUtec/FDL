"""Shared helpers for the trained models."""
import numpy as np
import pandas as pd

from ..eval.metrics import block_index, timse_weights


class TimseWeight:
    """Maps an observed speed to its TIMSE weight, estimated on the training targets and stored as
    a 1-D lookup table (mean weight ~1 over the training pairs).

    thresholds='all', block_days=None   legacy hypothesis, w ~ -ln P(V >= v) (runs v1-v3)
    thresholds='unique', block_days=90  official definition applied to 90-day blocks of issue
                                        times, i.e. the size of the live evaluation window; the
                                        weight of a speed is averaged over the training blocks.
    """

    def __init__(self, grid_v=None, grid_w=None, floor=0.05, info=None):
        self.grid_v, self.grid_w, self.floor = grid_v, grid_w, floor
        self.info = info or {}

    def fit(self, Y, t0=None, thresholds="all", block_days=None, issue_hours_utc=None, n_grid=2000):
        Y = np.asarray(Y, float)
        if Y.ndim == 1:
            Y = Y[:, None]
        rows = np.ones(len(Y), bool)
        if t0 is not None and issue_hours_utc is not None:
            rows = np.isin(pd.DatetimeIndex(pd.to_datetime(np.asarray(t0), utc=True)).hour, issue_hours_utc)
        if block_days and t0 is not None:
            b = block_index(t0, block_days)
            ys, ws = [], []
            for i in np.unique(b[rows]):
                y = Y[rows & (b == i)].ravel()
                y = y[np.isfinite(y)]
                if y.size:
                    ys.append(y); ws.append(timse_weights(y, thresholds))
            y, w = np.concatenate(ys), np.concatenate(ws)
        else:
            y = Y[rows].ravel()
            y = y[np.isfinite(y)]
            w = timse_weights(y, thresholds)
        o = np.argsort(y, kind="mergesort")
        y, w = y[o], w[o]
        edges = np.unique(np.quantile(y, np.linspace(0, 1, n_grid + 1)))
        k = np.clip(np.searchsorted(edges, y, side="right") - 1, 0, len(edges) - 2)
        cnt = np.bincount(k, minlength=len(edges) - 1)
        ok = cnt > 0
        gv = (np.bincount(k, y, len(edges) - 1)[ok] / cnt[ok])
        gw = np.maximum.accumulate(np.bincount(k, w, len(edges) - 1)[ok] / cnt[ok])   # monotone in v
        gw = gw / np.mean(np.interp(y, gv, gw))
        self.grid_v, self.grid_w = gv, gw
        self.info = {"thresholds": thresholds, "block_days": block_days, "n_pairs": int(y.size),
                     "w_at": {str(v): float(np.interp(v, gv, gw)) for v in (350, 400, 500, 600, 700, 800)}}
        return self

    def __call__(self, y):
        w = np.interp(y, self.grid_v, self.grid_w)
        return np.where(np.isfinite(y), np.maximum(w, self.floor), 0.0).astype(np.float32)

    def to_dict(self):
        return {"grid_v": np.asarray(self.grid_v).tolist(), "grid_w": np.asarray(self.grid_w).tolist(),
                "floor": self.floor, "info": self.info}

    @classmethod
    def from_dict(cls, d):
        return cls(np.array(d["grid_v"]), np.array(d["grid_w"]), d["floor"], d.get("info"))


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
