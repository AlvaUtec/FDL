"""Forecast metrics.

TIMSE (Threshold-Integrated MSE) is the official Benchlab ranking metric. Definition from the
participant briefing / FAQ (18 Oct 2026): the thresholds are the UNIQUE observed speeds of the
evaluation set; for each threshold tau_j take the MSE over the (forecast, observation) pairs whose
observation is >= tau_j; TIMSE is the plain mean over thresholds. No weighting by lead time; it is
recomputed on the final series. We read "above the threshold" as >= (with > the largest
threshold would select no pair); the official scorer, once public, settles it.

    TIMSE = (1/J) sum_j MSE( y_i >= u_j ),   u_1 < ... < u_J the unique observed values
          = mean_i w_i e_i^2,   w_i = (n/J) sum_{j: u_j <= y_i} 1 / N_j,   N_j = #(y >= u_j)

`thresholds="all"` reproduces our earlier hypothesis (every observation is a threshold, ties
included), which is what the tables before 19 Oct 2026 report as "TIMSE".

Because the thresholds are the unique values, TIMSE depends on the size of the evaluation set:
with years of data and 0.1 km/s resolution almost every value in the bulk repeats, so the unique
thresholds become a uniform grid in speed and the tail weighs much more than over a 3-month live
window, where most values are unique. `timse_blocks` therefore scores 90-day blocks (the length of
the live evaluation) and is the headline number for model selection.

Lower is better. Pairs with a missing prediction or observation are dropped.
"""
import os

import numpy as np
import pandas as pd

BLOCK_ORIGIN = "2000-01-01"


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


def _check(thresholds):
    if thresholds not in ("unique", "all"):
        raise ValueError(f"thresholds must be 'unique' or 'all', got {thresholds!r}")


def timse_weights(y, thresholds="unique"):
    """Per-sample weights w_i such that TIMSE(y, yhat) = mean(w_i * e_i^2) on this set of y."""
    _check(thresholds)
    y = np.asarray(y, float).ravel()
    n = y.size
    if n == 0:
        return np.empty(0)
    order = np.argsort(y, kind="mergesort")
    w = np.empty(n)
    if thresholds == "all":
        at_risk = n - np.arange(n)                         # legacy: ties counted one by one
        w[order] = np.cumsum(1.0 / at_risk)
        return w
    ys = y[order]
    first = np.r_[True, ys[1:] != ys[:-1]]
    start = np.flatnonzero(first)                          # first sorted index of each unique value
    n_ge = n - start                                       # N_j = #(y >= u_j)
    c = np.cumsum(1.0 / n_ge)
    g = np.cumsum(first) - 1                               # unique-value index of each sorted sample
    w[order] = (n / start.size) * c[g]
    return w


def timse(y, yhat, thresholds="unique", max_quantile=1.0):
    """Threshold-integrated MSE. thresholds='unique' is the official definition; 'all' is the
    pre-19-Oct hypothesis. max_quantile<1 drops the top thresholds (diagnostic only)."""
    _check(thresholds)
    y, p = _pair(y, yhat)
    if not y.size:
        return np.nan
    order = np.argsort(y, kind="mergesort")
    ys = y[order]
    e2 = ((p - y) ** 2)[order]
    tail = np.cumsum(e2[::-1])[::-1] / (y.size - np.arange(y.size))   # MSE over sorted[i:]
    if thresholds == "unique":
        tail = tail[np.r_[True, ys[1:] != ys[:-1]]]                   # MSE over y >= u_j
    k = max(1, int(np.ceil(max_quantile * tail.size)))
    return float(tail[:k].mean())


def block_index(t0, block_days=90, origin=BLOCK_ORIGIN):
    """Integer block id of each issue time (fixed origin so blocks line up across runs)."""
    t0 = pd.DatetimeIndex(pd.to_datetime(np.asarray(t0), utc=True))
    o = pd.Timestamp(origin, tz="UTC")
    return np.asarray((t0 - o) // pd.Timedelta(days=block_days), dtype=np.int64)


def timse_blocks(y, yhat, t0, block_days=90, min_coverage=0.5, thresholds="unique", origin=BLOCK_ORIGIN):
    """TIMSE of each block of issue times. y, yhat: (N, H) or (N,); t0: (N,).
    Blocks with fewer than min_coverage x (largest block's issue times) are dropped.
    Returns a DataFrame indexed by block id: block_start, n_t0, n_pairs, TIMSE."""
    y = np.asarray(y, float)
    yhat = np.asarray(yhat, float)
    b = block_index(t0, block_days, origin)
    ids, counts = np.unique(b, return_counts=True)
    keep = ids[counts >= min_coverage * counts.max()] if ids.size else ids
    o = pd.Timestamp(origin, tz="UTC")
    rows = []
    for i in keep:
        m = b == i
        yy, pp = _pair(y[m], yhat[m])
        rows.append({"block": int(i), "block_start": o + pd.Timedelta(days=block_days * int(i)),
                     "n_t0": int(m.sum()), "n_pairs": int(yy.size),
                     "TIMSE": timse(yy, pp, thresholds) if yy.size else np.nan})
    return pd.DataFrame(rows).set_index("block") if rows else pd.DataFrame(
        columns=["block_start", "n_t0", "n_pairs", "TIMSE"])


def timse_90d(y, yhat, t0, block_days=90, **kw):
    """Headline metric: mean TIMSE (unique thresholds) over 90-day blocks of issue times."""
    t = timse_blocks(y, yhat, t0, block_days, **kw)
    return float(t["TIMSE"].mean()) if len(t) else np.nan


def summarize(y, yhat):
    return {"TIMSE": timse(y, yhat, "all"), "TIMSE_u": timse(y, yhat, "unique"), "RMSE": rmse(y, yhat),
            "MAE": mae(y, yhat), "bias": bias(y, yhat), "n": int(_pair(y, yhat)[0].size)}


def per_horizon(obs, pred, metric=rmse):
    """obs, pred: (N, H) arrays -> Series indexed by lead hour 1..H."""
    H = obs.shape[1]
    return pd.Series([metric(obs[:, k], pred[:, k]) for k in range(H)],
                     index=pd.RangeIndex(1, H + 1, name="lead_h"))


# ---------------------------------------------------------------------------------------------------------------
# Official Benchlab score (Trillium, 13 Nov 2026; replaces TIMSE as the ranking metric). For each lead l, over all
# the issue times of the evaluation window:
#     o_l = sqrt( mean_i e_il^2 )                 ordinary RMSE
#     w_l = sqrt( mean_i w(obs_il) e_il^2 )       tail-weighted RMSE
#     score = (1/72) sum_l sqrt(o_l * w_l)        lower is better
# M1 (25 Nov): weight="pct" is the published scorer (starter kit, scoring_demo/swp_scoring/core/metric.py,
# timse_percentile): TIMSE_l = 1 / (v_max - v_min) * sum_{k=0}^{99} (q_{k+1} - q_k) * M_k, with q_k the linear
# quantiles k / 100 of that lead's observations and M_k the MSE over the observations >= q_k; w_l = sqrt(TIMSE_l).
# It is the default. "timse" (unique-value thresholds, the first hypothesis: 97.84 / 92.65 / 91.72 on the demo where
# the scorer gives 107.77 / 106.46 / 93.51), "v" and "v2" are kept only to reproduce the numbers of 13-19 Nov.
OFFICIAL_WEIGHT = os.environ.get("SWP_OFFICIAL_WEIGHT", "pct")     # "timse" reproduces 13-19 Nov
PCT_INTERVALS = 100


def timse_percentile(y, yhat, n=PCT_INTERVALS, method="linear"):
    """TIMSE of the published scorer for ONE lead's valid pairs: the body of
    scoring_demo/swp_scoring/core/metric.py::timse_percentile (starter kit 75891df), statement by statement.
    Constant observations (v_max == v_min) give 0, as there."""
    observed = np.asarray(y, dtype=float).ravel()
    predicted = np.asarray(yhat, dtype=float).ravel()
    m = observed.size
    if m == 0:
        raise ValueError("timse_percentile() requires at least one pair")
    span = observed.max() - observed.min()
    if span == 0.0:
        return 0.0
    q = np.quantile(observed, np.arange(n + 1) / n, method=method)
    widths = np.diff(q)
    order = np.argsort(observed, kind="stable")
    v_sorted = observed[order]
    sq_err_sorted = ((observed - predicted) ** 2)[order]
    suffix_sum = np.concatenate([np.cumsum(sq_err_sorted[::-1])[::-1], [0.0]])
    first = np.searchsorted(v_sorted, q[:-1], side="left")     # first sorted index with v >= q_k
    n_k = m - first                                            # >= 1, since every q_k <= v_max
    m_k = suffix_sum[first] / n_k
    return float(np.sum(np.where(widths > 0, widths * m_k, 0.0)) / span)


def timse_percentile_weights(y, n=PCT_INTERVALS, method="linear"):
    """Per-sample weights w_i with timse_percentile(y, yhat) = mean(w_i * e_i^2) on this set of y (what the fits
    and the block tables use; zeros when the observations are constant, as the scorer's TIMSE is 0 there)."""
    y = np.asarray(y, float).ravel()
    if y.size == 0:
        return np.empty(0)
    span = y.max() - y.min()
    if span == 0.0:
        return np.zeros(y.size)
    q = np.quantile(y, np.arange(n + 1) / n, method=method)
    n_ge = y.size - np.searchsorted(np.sort(y), q[:-1], side="left")       # #(y >= q_k)
    c = np.cumsum(np.diff(q) / (span * n_ge))
    return y.size * c[np.searchsorted(q[:-1], y, side="right") - 1]         # the thresholds q_k <= y_i


def official_weights(y, weight=OFFICIAL_WEIGHT):
    y = np.asarray(y, float)
    if weight == "pct":
        return timse_percentile_weights(y)
    if weight == "timse":
        return timse_weights(y, "unique")
    if weight == "v":
        return y / y.mean()
    if weight == "v2":
        return y ** 2 / np.mean(y ** 2)
    raise ValueError(f"unknown weight {weight!r}")


def official_lead_terms(Y, P, weight=OFFICIAL_WEIGHT):
    """Y, P: (N, H). Returns (o, w) arrays of shape (H,): RMSE and weighted RMSE per lead (pairs with a missing
    value dropped per lead)."""
    Y = np.asarray(Y, float)
    P = np.asarray(P, float)
    H = Y.shape[1]
    o, w = np.full(H, np.nan), np.full(H, np.nan)
    for k in range(H):
        m = np.isfinite(Y[:, k]) & np.isfinite(P[:, k])
        if not m.any():
            continue
        e2 = (P[m, k] - Y[m, k]) ** 2
        o[k] = np.sqrt(e2.mean())
        w[k] = np.sqrt(np.mean(official_weights(Y[m, k], weight) * e2))
    return o, w


def official_score(Y, P, weight=OFFICIAL_WEIGHT, leads=None):
    """Mean over leads of sqrt(RMSE_l * weighted RMSE_l). leads: slice of lead indices (0-based) to average."""
    o, w = official_lead_terms(Y, P, weight)
    s = np.sqrt(o * w)
    if leads is not None:
        s = s[leads]
    return float(np.nanmean(s))


def official_blocks(Y, P, t0, block_days=90, weight=OFFICIAL_WEIGHT, min_coverage=0.5, origin=BLOCK_ORIGIN):
    """Official score per block of issue times (each block scored as its own competition window).
    Returns a DataFrame indexed by block: block_start, n_t0, score, rmse, wrmse (means over leads)."""
    Y = np.asarray(Y, float)
    P = np.asarray(P, float)
    b = block_index(t0, block_days, origin)
    ids, counts = np.unique(b, return_counts=True)
    keep = ids[counts >= min_coverage * counts.max()] if ids.size else ids
    o0 = pd.Timestamp(origin, tz="UTC")
    rows = []
    for i in keep:
        m = b == i
        o, w = official_lead_terms(Y[m], P[m], weight)
        rows.append({"block": int(i), "block_start": o0 + pd.Timedelta(days=block_days * int(i)), "n_t0": int(m.sum()),
                     "score": float(np.nanmean(np.sqrt(o * w))), "rmse": float(np.nanmean(o)),
                     "wrmse": float(np.nanmean(w))})
    return pd.DataFrame(rows).set_index("block") if rows else pd.DataFrame(
        columns=["block_start", "n_t0", "score", "rmse", "wrmse"])
