"""Reference forecasts that only need the ACE speed history.

All models are vectorised: predict(v, t0_pos, avail, H) -> (N, H).
Row i issues at index t0_pos[i] and may only use v[: avail[i] + 1]; step k targets v[t0_pos[i] + k].
"""
import numpy as np

CARRINGTON_H = 655          # 27.2753 d synodic rotation ~ 654.6 h


def last_valid_index(v):
    """For each i, index of the last finite value in v[: i + 1] (-1 if none)."""
    idx = np.where(np.isfinite(v), np.arange(len(v)), -1)
    return np.maximum.accumulate(idx)


class Naive:
    """Official Benchlab starter-kit baseline: repeat the last valid speed for 72 h.
    Returns NaN when the last valid observation is older than max_age_h (the starter kit fails)."""

    def __init__(self, max_age_h=72):
        self.max_age_h = max_age_h

    def predict(self, v, t0_pos, avail, H):
        lv = last_valid_index(v)[avail]
        ok = (lv >= 0) & (avail - lv <= self.max_age_h)
        val = np.where(ok, v[np.maximum(lv, 0)], np.nan)
        return np.repeat(val[:, None], H, axis=1)


class Recurrence27:
    """27-day recurrence: forecast for valid time t is the speed observed one solar
    rotation earlier. Short gaps are forward-filled (<= fill_h); otherwise falls back to Naive."""

    def __init__(self, period_h=CARRINGTON_H, fill_h=6, fallback=True):
        self.period_h, self.fill_h, self.fallback = period_h, fill_h, fallback

    def predict(self, v, t0_pos, avail, H):
        lv = last_valid_index(v)
        steps = np.arange(1, H + 1)
        src = t0_pos[:, None] + steps[None, :] - self.period_h
        assert (src <= avail[:, None]).all(), "recurrence source must be already available"
        src = np.clip(src, 0, len(v) - 1)
        j = lv[src]
        ok = (j >= 0) & (src - j <= self.fill_h)
        out = np.where(ok, v[np.maximum(j, 0)], np.nan)
        if self.fallback:
            nv = Naive().predict(v, t0_pos, avail, H)
            out = np.where(np.isfinite(out), out, nv)
        return out


class TrailingMean:
    """Mean speed over the last `window_h` available hours (27 d by default)."""

    def __init__(self, window_h=CARRINGTON_H):
        self.window_h = window_h

    def predict(self, v, t0_pos, avail, H):
        f = np.isfinite(v)
        cs = np.concatenate([[0.0], np.cumsum(np.where(f, v, 0.0))])
        cn = np.concatenate([[0], np.cumsum(f)])
        lo = np.maximum(avail + 1 - self.window_h, 0)
        s, n = cs[avail + 1] - cs[lo], cn[avail + 1] - cn[lo]
        m = np.where(n > 0, s / np.maximum(n, 1), np.nan)
        return np.repeat(m[:, None], H, axis=1)


class PersistenceBlend:
    """Per-lead linear blend of Naive and Recurrence27 (+ intercept), weights fitted by
    least squares on a fit window. A classic, strong 'persistence ensemble' reference."""

    def __init__(self, fit_mask=None):
        self.fit_mask = fit_mask
        self.coef_ = None

    def predict(self, v, t0_pos, avail, H):
        a = Naive().predict(v, t0_pos, avail, H)
        b = Recurrence27().predict(v, t0_pos, avail, H)
        if self.coef_ is None:
            raise RuntimeError("call fit() first")
        c = self.coef_
        return c[:, 0] + c[:, 1] * a + c[:, 2] * b

    def fit(self, v, t0_pos, avail, H, obs):
        a = Naive().predict(v, t0_pos, avail, H)
        b = Recurrence27().predict(v, t0_pos, avail, H)
        m = self.fit_mask if self.fit_mask is not None else np.ones(len(avail), bool)
        coef = np.zeros((H, 3))
        for k in range(H):
            X = np.c_[np.ones(m.sum()), a[m, k], b[m, k]]
            y = obs[m, k]
            ok = np.isfinite(X).all(1) & np.isfinite(y)
            coef[k] = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
        self.coef_ = coef
        return self


BASELINES = {"naive": Naive, "recurrence27": Recurrence27,
             "trailing27_mean": TrailingMean, "blend": PersistenceBlend}
