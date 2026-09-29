"""Forecast metrics.

TIMSE (Threshold-Integrated MSE) is the official Benchlab ranking metric, but its exact
definition had not been published as of 2026-09-29. `timse` implements our working
hypothesis, to be replaced once the participant specification is released:

    TIMSE = mean_j  MSE( y_i >= tau_j ),   tau_j = every observed value (empirical CDF)
          = sum_i w_i e_i^2 / n,   w_i = sum_{j: tau_j <= y_i} 1 / #(y >= tau_j)   (~ -ln S(y_i))

Lower is better. Pairs with a missing prediction or observation are dropped.
"""
import numpy as np
import pandas as pd


def _pair(y, yhat):
    y, yhat = np.asarray(y, float).ravel(), np.asarray(yhat, float).ravel()
    m = np.isfinite(y) & np.isfinite(yhat)
    return y[m], yhat[m]


def rmse(y, yhat):
    y, p = _pair(y, yhat)
    return float(np.sqrt(np.mean((p - y) ** 2))) if y.size else np.nan


def mae(y, yhat):
    y, p = _pair(y, yhat)
    return float(np.mean(np.abs(p - y))) if y.size else np.nan


def bias(y, yhat):
    y, p = _pair(y, yhat)
    return float(np.mean(p - y)) if y.size else np.nan


def timse_weights(y):
    """Per-sample weights w_i such that TIMSE = mean(w_i * e_i^2) (hypothesis)."""
    y = np.asarray(y, float)
    n = y.size
    order = np.argsort(y, kind="mergesort")
    at_risk = n - np.arange(n)                  # #(y >= tau_j) for the j-th smallest
    w_sorted = np.cumsum(1.0 / at_risk)
    w = np.empty(n)
    w[order] = w_sorted
    return w


def timse(y, yhat, max_quantile=1.0):
    """Threshold-integrated MSE (hypothesis). max_quantile<1 drops the noisiest top thresholds."""
    y, p = _pair(y, yhat)
    if not y.size:
        return np.nan
    order = np.argsort(y, kind="mergesort")
    e2 = ((p - y) ** 2)[order]
    tail = np.cumsum(e2[::-1])[::-1] / (y.size - np.arange(y.size))   # MSE over y >= tau_j
    k = max(1, int(np.ceil(max_quantile * y.size)))
    return float(tail[:k].mean())


def summarize(y, yhat):
    return {"TIMSE": timse(y, yhat), "RMSE": rmse(y, yhat), "MAE": mae(y, yhat),
            "bias": bias(y, yhat), "n": int(_pair(y, yhat)[0].size)}


def per_horizon(obs, pred, metric=rmse):
    """obs, pred: (N, H) arrays -> Series indexed by lead hour 1..H."""
    H = obs.shape[1]
    return pd.Series([metric(obs[:, k], pred[:, k]) for k in range(H)],
                     index=pd.RangeIndex(1, H + 1, name="lead_h"))
