"""Candidate blend and regime correction (the same arithmetic as scripts/trained/blend_runs.py).

    blend = w(band) * A + (1 - w(band)) * B          A = v4h ensemble, B = image Ridge (x3h)
    y'    = blend + lam(band) * p * (expert - blend)  p, expert from the regime submodel (X3e-2)
Weights and lambda are fixed per lead band (chosen on validation 2017-2020); fit_* reproduce that choice.
18 Nov: fit_weights / fit_lambda take metric="timse" (as always: validation TIMSE_90d) or "official" (the
Benchlab ranking metric, mean over leads of sqrt(RMSE * weighted RMSE), per 90-day block of validation).
Phase D (18 Nov night, claude/fase_d_fdl.md), both optional and off unless the bundle carries their key:
    stack_members   one weight per model family and lead band instead of w * mean(families) + (1 - w) * image Ridge
    qmap            monotone piecewise-linear map of the output per lead band, applied after blend + regime
"""
import numpy as np

from ..eval.paired import block_table

BANDS = ((1, 24), (25, 48), (49, 72))


def per_lead(values, H=72, bands=BANDS):
    """Expand one value per band to an (H,) array."""
    out = np.full(H, np.nan)
    for (lo, hi), v in zip(bands, values):
        out[lo - 1:hi] = v
    return out


def blend(A, B, w):
    w = np.asarray(w)[None, :]
    return w * A + (1 - w) * B


def regime(bl, p, expert, lam):
    return bl + np.asarray(lam)[None, :] * p * (expert - bl)


def calibrate(y, calib, H=72, bands=BANDS):
    """Linear calibration per lead band, applied after blend + regime (16 Nov, for the official score):
        y' = y + a(band) + (b(band) - 1) * (y - center)
    calib = {"a": [a1, a2, a3], "b": [b1, b2, b3], "center": 400}. Identity when a = 0 and b = 1.
    Works on (H,) or (N, H) arrays."""
    if not calib:
        return y
    a = per_lead(calib["a"], H, bands)
    b = per_lead(calib["b"], H, bands)
    c = float(calib.get("center", 400.0))
    y = np.asarray(y, np.float64)
    return y + a + (b - 1.0) * (y - c)


FAMILIES = ("ridge", "xgb", "nn", "image")            # order of the stacking weights (phase_c_extra.py)


def stack_members(preds, weights, H=72, bands=BANDS):
    """Stacking of one member (phase D, D1): one weight per family and lead band (sum 1, chosen on validation
    with the official score by scripts/live/phase_c_extra.py) replaces w * mean(Ridge, XGBoost, NN) + (1 - w) * image:
        y[band] = sum_f weights[band][f] * preds[f][band]            f in FAMILIES = ridge, xgb, nn, image
    preds: {family: (H,) or (N, H)}; a family may be absent or None (it failed live). weights: one row of
    len(FAMILIES) per band. Returns the stacked prediction, or None when a missing family has a non-zero weight in
    some band: the caller then uses the member's ordinary blend (mean of the families that work), i.e. the
    mixed-loss member as measured, instead of renormalised weights that nobody measured."""
    W = np.asarray(weights, np.float64)
    if W.shape != (len(bands), len(FAMILIES)):
        raise ValueError(f"stack weights: expected {len(bands)} x {len(FAMILIES)}, got {W.shape}")
    have = {f: np.asarray(preds[f], np.float64) for f in FAMILIES if preds.get(f) is not None}
    if any(W[:, i].any() and f not in have for i, f in enumerate(FAMILIES)) or not have:
        return None
    out = np.full(next(iter(have.values())).shape, np.nan)
    for (lo, hi), w in zip(bands, W):
        acc = 0.0
        for i, f in enumerate(FAMILIES):
            if w[i]:
                acc = acc + w[i] * have[f][..., lo - 1:hi]
        out[..., lo - 1:hi] = acc
    return out


def qmap(y, q, H=72, bands=BANDS):
    """Monotone map of the output per lead band (phase D, D3), applied after blend + regime like calibrate:
    piecewise linear through the nodes (x[band][k], y[band][k]) and with slope 1 outside them (the offset of the
    end node continues), so it is continuous and never decreasing. q = {"x": [[..] per band], "y": [[..] per band]}
    (x strictly increasing, y non-decreasing). Identity when q is empty. Works on (H,) or (N, H) arrays."""
    if not q:
        return y
    y = np.asarray(y, np.float64)
    out = y.copy()
    for (lo, hi), xs, ys in zip(bands, q["x"], q["y"]):
        xs, ys = np.asarray(xs, np.float64), np.asarray(ys, np.float64)
        v = y[..., lo - 1:hi]
        out[..., lo - 1:hi] = np.interp(v, xs, ys) + (v - np.clip(v, xs[0], xs[-1]))
    return out


METRICS = {"timse": "TIMSE", "official": "SCORE"}      # fit_* metric -> column of paired.block_table


def timse90(Y, preds, t0, block_days=90):
    tab = block_table(Y, preds, t0, block_days=block_days)
    return tab.groupby("model").TIMSE.mean()


def score90(Y, preds, t0, metric="timse", block_days=90):
    """Mean over 90-day blocks of the chosen metric, per model: "timse" (= timse90) or "official"."""
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r} (timse | official)")
    tab = block_table(Y, preds, t0, block_days=block_days)
    return tab.groupby("model")[METRICS[metric]].mean()


def fit_weights(A, B, Y, t0, grid=0.05, bands=BANDS, metric="timse"):
    """w per band minimising the validation metric (TIMSE_90d, or the official score per 90-day block) of
    w A + (1 - w) B (rows given are validation)."""
    ws = np.round(np.arange(0, 1 + 1e-9, grid), 4)
    out = []
    for lo, hi in bands:
        sl = slice(lo - 1, hi)
        sc = score90(Y[:, sl], {f"{w:.4f}": w * A[:, sl] + (1 - w) * B[:, sl] for w in ws}, t0, metric)
        out.append(float(sc.idxmin()))
    return out


def fit_lambda(bl, p, expert, Y, t0, grid=(0.0, 0.25, 0.5, 0.75, 1.0), bands=BANDS, metric="timse"):
    out = []
    for lo, hi in bands:
        sl = slice(lo - 1, hi)
        P = {f"{lam:.2f}": bl[:, sl] + lam * p[:, sl] * (expert[:, sl] - bl[:, sl]) for lam in grid}
        out.append(float(score90(Y[:, sl], P, t0, metric).idxmin()))
    return out
