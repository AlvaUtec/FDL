"""Candidate blend and regime correction (the same arithmetic as scripts/trained/blend_runs.py).

    blend = w(band) * A + (1 - w(band)) * B          A = v4h ensemble, B = image Ridge (x3h)
    y'    = blend + lam(band) * p * (expert - blend)  p, expert from the regime submodel (X3e-2)
Weights and lambda are fixed per lead band (chosen on validation 2017-2020); fit_* reproduce that choice.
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


def timse90(Y, preds, t0, block_days=90):
    tab = block_table(Y, preds, t0, block_days=block_days)
    return tab.groupby("model").TIMSE.mean()


def fit_weights(A, B, Y, t0, grid=0.05, bands=BANDS):
    """w per band minimising the validation TIMSE_90d of w A + (1 - w) B (rows given are validation)."""
    ws = np.round(np.arange(0, 1 + 1e-9, grid), 4)
    out = []
    for lo, hi in bands:
        sl = slice(lo - 1, hi)
        sc = timse90(Y[:, sl], {f"{w:.4f}": w * A[:, sl] + (1 - w) * B[:, sl] for w in ws}, t0)
        out.append(float(sc.idxmin()))
    return out


def fit_lambda(bl, p, expert, Y, t0, grid=(0.0, 0.25, 0.5, 0.75, 1.0), bands=BANDS):
    out = []
    for lo, hi in bands:
        sl = slice(lo - 1, hi)
        P = {f"{lam:.2f}": bl[:, sl] + lam * p[:, sl] * (expert[:, sl] - bl[:, sl]) for lam in grid}
        out.append(float(timse90(Y[:, sl], P, t0).idxmin()))
    return out
