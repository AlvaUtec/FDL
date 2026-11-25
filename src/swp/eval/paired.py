"""Paired comparison of forecasts on 90-day blocks (the length of the live evaluation).

Each change to the system is judged by the per-block TIMSE difference against a reference on the
SAME (t0, lead) pairs:
    rel_b = TIMSE_b(candidate) / TIMSE_b(reference) - 1        (negative = candidate better)
We report the mean and median of rel_b, the share of blocks where the candidate wins (also the
empirical chance of winning a 3-month live window), a bootstrap CI over blocks for the mean of
rel_b and for the ratio of mean TIMSE, and a two-sided sign-test p-value. Small gains (1-2 %)
count when the CI excludes 0 and the candidate wins most blocks.
"""
from math import comb

import numpy as np
import pandas as pd

from .metrics import BLOCK_ORIGIN, OFFICIAL_WEIGHT, bias, block_index, official_weights, rmse, timse


def common_mask(Y, preds):
    """(N, H) bool: observation and every prediction finite."""
    m = np.isfinite(np.asarray(Y, float))
    for p in preds.values():
        m &= np.isfinite(np.asarray(p, float))
    return m


def _official(y, ok, preds, weight):
    """Official Benchlab score of each model on one block: mean over leads of sqrt(RMSE_l * weighted RMSE_l),
    on the common pairs `ok` (leads without pairs are skipped). y: (n, H); returns {model: score}."""
    n = ok.sum(0)
    use = n > 0
    W = np.zeros(y.shape)
    for k in np.flatnonzero(use):
        W[ok[:, k], k] = official_weights(y[ok[:, k], k], weight)
    out = {}
    for name, p in preds.items():
        e2 = np.where(ok, (np.asarray(p, float) - y) ** 2, 0.0)
        o = np.sqrt(e2[:, use].sum(0) / n[use])
        w = np.sqrt((W * e2)[:, use].sum(0) / n[use])
        out[name] = float(np.mean(np.sqrt(o * w))) if use.any() else np.nan
    return out


def block_table(Y, preds, t0, rows=None, block_days=90, min_coverage=0.5, origin=BLOCK_ORIGIN,
                thresholds="unique", score_weight=OFFICIAL_WEIGHT):
    """Long table (block, block_start, model, TIMSE, RMSE, bias, SCORE, n_t0, n_pairs) on common pairs.
    rows: optional bool mask over issue times (split, cadence). SCORE (18 Nov) = official Benchlab score of the
    block scored as its own window (swp.eval.metrics.official_score; the columns of Y are the leads), with the
    weight `score_weight` (M1, 25 Nov: "pct" = the published scorer, the default; "timse", "v", "v2" = 13-19 Nov); paired(..., metric="SCORE") compares it."""
    Y = np.asarray(Y, float)
    N = Y.shape[0]
    rows = np.ones(N, bool) if rows is None else np.asarray(rows, bool)
    ok = common_mask(Y, preds) & rows[:, None]
    b = block_index(t0, block_days, origin)
    ids, counts = np.unique(b[rows], return_counts=True)
    if not ids.size:
        return pd.DataFrame(columns=["block", "block_start", "model", "TIMSE", "RMSE", "bias", "SCORE", "n_t0",
                                     "n_pairs"])
    keep = ids[counts >= min_coverage * counts.max()]
    o = pd.Timestamp(origin, tz="UTC")
    out = []
    for i in keep:
        r = rows & (b == i)
        okr = ok[r]
        y = Y[r][okr]
        sc = _official(Y[r], okr, {name: np.asarray(p, float)[r] for name, p in preds.items()}, score_weight)
        for name, p in preds.items():
            pp = np.asarray(p, float)[r][okr]
            out.append({"block": int(i), "block_start": o + pd.Timedelta(days=block_days * int(i)),
                        "model": name, "TIMSE": timse(y, pp, thresholds) if y.size else np.nan,
                        "RMSE": rmse(y, pp), "bias": bias(y, pp), "SCORE": sc[name], "n_t0": int(r.sum()),
                        "n_pairs": int(y.size)})
    return pd.DataFrame(out)


def sign_test_p(k, n):
    """Two-sided exact binomial (p=0.5) p-value for k wins out of n."""
    if n == 0:
        return np.nan
    tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return float(min(1.0, 2 * tail))


def paired(table, cand, ref, metric="TIMSE", n_boot=5000, seed=0, ci=0.95):
    """Compare model `cand` with `ref` on the blocks of `table` (output of block_table)."""
    piv = table.pivot_table(index="block", columns="model", values=metric)
    piv = piv[[cand, ref]].dropna()
    a, r = piv[cand].to_numpy(), piv[ref].to_numpy()
    n = len(a)
    if n == 0:
        return {"cand": cand, "ref": ref, "n_blocks": 0}
    rel = a / r - 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_rel = rel[idx].mean(axis=1)
    boot_ratio = a[idx].mean(axis=1) / r[idx].mean(axis=1) - 1.0
    lo, hi = (1 - ci) / 2, 1 - (1 - ci) / 2
    wins = int((rel < 0).sum())
    return {"cand": cand, "ref": ref, "metric": metric, "n_blocks": n,
            f"{metric}_cand": float(a.mean()), f"{metric}_ref": float(r.mean()),
            "mean_rel": float(rel.mean()), "median_rel": float(np.median(rel)),
            "ci_lo": float(np.quantile(boot_rel, lo)), "ci_hi": float(np.quantile(boot_rel, hi)),
            "ratio_of_means": float(a.mean() / r.mean() - 1.0),
            "ratio_ci_lo": float(np.quantile(boot_ratio, lo)), "ratio_ci_hi": float(np.quantile(boot_ratio, hi)),
            "frac_blocks_better": wins / n, "sign_test_p": sign_test_p(wins, n)}


def verdict(res, min_frac=0.6):
    """'better' / 'worse' / 'tie' from a paired() result (CI excludes 0 and most blocks agree)."""
    if not res.get("n_blocks"):
        return "n/a"
    if res["ci_hi"] < 0 and res["frac_blocks_better"] >= min_frac:
        return "better"
    if res["ci_lo"] > 0 and res["frac_blocks_better"] <= 1 - min_frac:
        return "worse"
    return "tie"
