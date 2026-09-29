"""Rolling-origin backtest that mimics Benchlab live execution.

- Issue times t0 every 6 h (00/06/12/18 UTC).
- At t0 a model may only see rows labelled <= t0 - availability_lag_h
  (hourly averages are labelled by the start of the hour, so the row labelled t0-1h
  is the last complete one at t0).
- Target for forecast step k (k = 1..72) is the row labelled t0 + k h.
Models implement `predict(v, t0_pos, avail, H) -> (N, H)` on the raw hourly array `v`;
row i may only use v[: avail[i] + 1] and its step k targets v[t0_pos[i] + k].
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .metrics import per_horizon, rmse, summarize


@dataclass
class Backtest:
    series: pd.Series                   # hourly, regular UTC index, NaN = missing
    horizon_h: int = 72
    issue_hours_utc: tuple = (0, 6, 12, 18)
    availability_lag_h: int = 1
    start: str | None = None
    end: str | None = None
    preds: dict = field(default_factory=dict)

    def __post_init__(self):
        s = self.series.asfreq("1h")
        self.v = s.to_numpy(dtype=float)
        self.index = s.index
        pos = np.arange(len(s))
        ok = np.isin(s.index.hour, self.issue_hours_utc) & (s.index.minute == 0)
        if self.start:
            ok &= s.index >= pd.Timestamp(self.start, tz="UTC")
        if self.end:
            ok &= s.index <= pd.Timestamp(self.end, tz="UTC")
        ok &= (pos - self.availability_lag_h >= 0) & (pos + self.horizon_h < len(s))
        self.t0_pos = pos[ok]
        self.t0 = s.index[ok]
        self.avail = self.t0_pos - self.availability_lag_h
        steps = np.arange(1, self.horizon_h + 1)
        self.obs = self.v[self.t0_pos[:, None] + steps[None, :]]

    def run(self, name, model):
        p = np.asarray(model.predict(self.v, self.t0_pos, self.avail, self.horizon_h), float)
        assert p.shape == self.obs.shape, (p.shape, self.obs.shape)
        self.preds[name] = p
        return p

    def fit(self, model, start=None, end=None):
        """Fit a model that has .fit(v, t0_pos, avail, H, obs) on issue times in [start, end]."""
        m = self.mask(start, end)
        model.fit_mask = m
        return model.fit(self.v, self.t0_pos, self.avail, self.horizon_h, self.obs)

    def mask(self, start=None, end=None):
        m = np.ones(len(self.t0), bool)
        if start:
            m &= self.t0 >= pd.Timestamp(start, tz="UTC")
        if end:
            m &= self.t0 <= pd.Timestamp(end, tz="UTC")
        return m

    def scores(self, start=None, end=None, common=True):
        """Overall metrics over all leads. common=True scores every model on the same
        (t0, lead) pairs (where all models produced a value)."""
        m = self.mask(start, end)
        obs = self.obs[m].copy()
        if common:
            for p in self.preds.values():
                obs[~np.isfinite(p[m])] = np.nan
        rows = {k: summarize(obs, p[m]) for k, p in self.preds.items()}
        return pd.DataFrame(rows).T.sort_values("TIMSE")

    def by_horizon(self, metric=rmse, start=None, end=None):
        m = self.mask(start, end)
        return pd.DataFrame({k: per_horizon(self.obs[m], p[m], metric) for k, p in self.preds.items()})

    def by_year(self, metric=rmse):
        yrs = self.t0.year
        return pd.DataFrame({k: pd.Series({y: metric(self.obs[yrs == y], p[yrs == y])
                                           for y in np.unique(yrs)}) for k, p in self.preds.items()})

    def to_frame(self, name, t0=None):
        """Long DataFrame (t0, valid_time, lead_h, obs, pred) for one model — handy for saving."""
        p = self.preds[name]
        H = self.horizon_h
        df = pd.DataFrame({
            "t0": np.repeat(self.t0, H),
            "lead_h": np.tile(np.arange(1, H + 1), len(self.t0)),
            "obs": self.obs.ravel(), "pred": p.ravel()})
        df["valid_time"] = df["t0"] + pd.to_timedelta(df["lead_h"], unit="h")
        return df if t0 is None else df[df.t0 == pd.Timestamp(t0, tz="UTC")]
