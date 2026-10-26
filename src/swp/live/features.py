"""In-situ (ACE) features for single issue times, as live: each t0 is built from a trailing slice of the
hourly frame in which every row after the last usable one is blanked.

The offline dataset (features.dataset.build) computes all issue times at once from the full frame. That
cannot simulate a gap at the END of the data for one issue time without also deleting those hours from
the history of later issue times, so the robustness tests (X7) and the live module use this per-t0 path.
With hide_h = 0 it reproduces the offline features exactly (tests/test_live.py; parity variant of X7).
"""
import copy

import numpy as np
import pandas as pd

from ..features import dataset as D

YEAR_H = 365 * 24
HIST_H = YEAR_H + 2 * 24          # rows before t0 in each slice: V_mean_365d needs a full year behind the
                                  # last usable row; everything else looks back less (2 rotations + 1 d)


def insitu_cfg(cfg):
    """The config without the image / solar blocks: only the ACE part of the features."""
    c = copy.deepcopy(cfg)
    for k in ("aia", "surya", "solar_cycle"):
        c.pop(k, None)
    return c


def features_at(frame, t0, cfg, hide_h=0, seq_hours=168, keep=(), noise=None, seed=0):
    """In-situ features for the issue times t0 (iterable of timestamps / ns ints).

    frame   hourly frame (time index labelled at the start of the hour, columns V N T Bt Bz [+ src_omni])
    cfg     run config (dataset.availability_lag_h, compression, ...); image blocks are ignored
    hide_h  extra hours blanked before the last usable row (0 = as in training; 1 = the live ACE latency
            without the rtsw fill; more = an ACE gap that reaches t0)
    keep    columns that stay available in the hidden hours (task 30, rtsw fill: e.g. ("V", "Bt") when the
            1-minute feed only carries speed and |B|); the other columns of those hours are missing
    noise   {column: sd} Gaussian error added to the kept values (reconstruction from a partial hour)
    Returns dict: X (n, F) float32, names, base (n,), channels (n, seq_hours, C) float32 = the CNN window
    ending at the last row the model treats as usable (t0 - lag), with blanked rows as NaN, t0 (n,) int64 ns.
    Raises if the frame does not reach HIST_H hours before a t0.
    """
    c = insitu_cfg(cfg)
    lag, H = c["dataset"]["availability_lag_h"], c["dataset"]["horizon_h"]
    idx = frame.index
    t0 = pd.DatetimeIndex(pd.to_datetime(np.asarray(list(t0)), utc=True)).as_unit("ns")
    loc = idx.get_indexer(t0)
    if (loc < 0).any():
        raise KeyError(f"{int((loc < 0).sum())} issue times are not rows of the frame")
    Xs, bases, wins, names = [], [], [], None
    for p in loc:
        lo = p - HIST_H
        if lo < 0:
            raise ValueError(f"frame starts less than {HIST_H} h before {idx[p]}")
        sl = frame.iloc[lo:p + 1].copy()
        cut = len(sl) - 1 - lag - hide_h            # last usable row of the slice
        kept = sl.iloc[cut + 1:cut + 1 + hide_h][list(keep)].copy() if keep and hide_h else None
        sl.iloc[cut + 1:, :] = np.nan
        if kept is not None:
            for col, sd in (noise or {}).items():
                if col in kept:
                    r = np.random.default_rng([seed, int(p)]).normal(0.0, sd, len(kept))
                    kept[col] = (kept[col].to_numpy(np.float64) + r).astype(kept[col].dtype)
            sl.loc[kept.index, kept.columns] = kept
        fut = pd.DataFrame(np.nan, columns=sl.columns,
                           index=pd.date_range(sl.index[-1] + pd.Timedelta(hours=1), periods=H, freq="1h",
                                               unit="ns", name=sl.index.name))
        sl = pd.concat([sl, fut.astype(sl.dtypes.to_dict())])
        ds, meta = D.build(sl, c, positions=[HIST_H])
        Xs.append(ds["X_tab"][0])
        bases.append(ds["base"][0])
        ch = ds["channels"]
        a = HIST_H - lag
        wins.append(ch[a - seq_hours + 1:a + 1])
        names = meta["feature_names"]
    return {"X": np.stack(Xs).astype(np.float32), "names": names, "base": np.asarray(bases, np.float32),
            "channels": np.stack(wins).astype(np.float32), "t0": t0.asi8}
