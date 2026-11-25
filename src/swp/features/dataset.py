"""Supervised dataset for the trained models (one sample per issue time t0).

Every feature only uses rows labelled <= t0 - availability_lag_h, exactly like the
Backtest and like live Benchlab execution. Targets are the raw observations at t0+1 … t0+H
(NaN when missing; losses and metrics mask them).

Saved as plain .npy files in a directory (fast, memory-mappable):
    X_tab (N, F) float32   tabular features (NaN allowed)
    Y (N, H) float32       observed speed at t0+k
    base (N,) float32      persistence reference used for residual targets
    t0 (N,) int64 ns, pos (N,) int64, split (N,) int8 (0 train, 1 val, 2 test, 3 holdout, -1 purged/gap)
    channels (T, C) float32  hourly inputs for the CNN (V, logN, logT, Bt, Bz), NaN = missing
    meta.json              feature names, channel names, frame start, config
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.frame import CHANNELS

ROT = 655                   # ~27.27 d synodic rotation in hours
SPLIT_CODES = {"train": 0, "val": 1, "test": 2, "holdout": 3}


def causal_ffill(x, limit=None):
    """Forward fill along time using only the past; `limit` = max hours carried."""
    idx = np.where(np.isfinite(x), np.arange(len(x)), -1)
    last = np.maximum.accumulate(idx)
    out = np.where(last >= 0, x[np.maximum(last, 0)], np.nan)
    if limit is not None:
        out[(np.arange(len(x)) - last) > limit] = np.nan
    return out.astype(np.float32), last


class _Win:
    """O(1) window means/stds over [i-w+1, i] ignoring NaN, via cumulative sums."""

    def __init__(self, x):
        f = np.isfinite(x)
        z = np.where(f, x, 0.0).astype(np.float64)
        self.cs = np.concatenate([[0.0], np.cumsum(z)])
        self.c2 = np.concatenate([[0.0], np.cumsum(z * z)])
        self.cn = np.concatenate([[0], np.cumsum(f)])

    def _sums(self, end, w):
        end = np.asarray(end)
        lo = np.clip(end - w + 1, 0, None)
        hi = np.clip(end + 1, 0, None)
        return self.cs[hi] - self.cs[lo], self.c2[hi] - self.c2[lo], self.cn[hi] - self.cn[lo]

    def mean(self, end, w):
        s, _, n = self._sums(end, w)
        return np.where(n > 0, s / np.maximum(n, 1), np.nan).astype(np.float32)

    def std(self, end, w):
        s, s2, n = self._sums(end, w)
        m = s / np.maximum(n, 1)
        v = np.maximum(s2 / np.maximum(n, 1) - m * m, 0)
        return np.where(n > 1, np.sqrt(v), np.nan).astype(np.float32)

    def frac_missing(self, end, w):
        _, _, n = self._sums(end, w)
        return (1 - n / w).astype(np.float32)


def channel_matrix(frame):
    """(T, C) float32 with log-transformed density and temperature."""
    m = np.stack([frame["V"].to_numpy(np.float64),
                  np.log10(np.clip(frame["N"].to_numpy(np.float64), 0.01, None)),
                  np.log10(np.clip(frame["T"].to_numpy(np.float64), 1e3, None)),
                  frame["Bt"].to_numpy(np.float64),
                  frame["Bz"].to_numpy(np.float64)], axis=1)
    return m.astype(np.float32)


def assign_splits(t0, splits_cfg, horizon_h):
    """Split code per issue time. Each split is [start, end] by calendar day (end=None: to the end
    of the data). The last `horizon_h` hours of every bounded split are purged so no target falls
    in the next split; days not covered by any split (explicit gaps, e.g. 90 d) stay -1."""
    split = np.full(len(t0), -1, np.int8)
    t0 = pd.DatetimeIndex(t0)
    for name, (a, b) in splits_cfg.items():
        lo = pd.Timestamp(a, tz="UTC")
        hi = pd.Timestamp(b, tz="UTC") + pd.Timedelta(hours=23) if b else t0.max()
        purge = pd.Timedelta(hours=horizon_h) if b else pd.Timedelta(0)
        split[(t0 >= lo) & (t0 <= hi - purge)] = SPLIT_CODES[name]
    return split


def compression_features(frame, a, relative=False):
    """Exp X3h ("si los vientos solares empujan"): a fast stream compresses the slow wind ahead of it
    (stream interaction region, SIR), so at L1 the density, the field and the total perpendicular
    pressure rise hours before the speed does (Jian et al. 2006 identify SIRs by the peak of
    Pt = B^2 / 2 mu0 + N k T). Features at the last usable row a (3 h means, NaN-aware):
      log10 Pt, log10 Pdyn (= m_p N V^2) and their rise over the last 6 / 12 / 24 h; log10 Pt over its
      7-day mean; rise of log10 N and of Bt over 6 / 12 / 24 h; and the product of the positive
      12 h rises of log10 N and Bt (both up together = compression)."""
    N = frame["N"].to_numpy(np.float64)
    V = frame["V"].to_numpy(np.float64)
    T = frame["T"].to_numpy(np.float64)
    B = frame["Bt"].to_numpy(np.float64)
    pt = B ** 2 * 3.979e-4 + N * T * 1.381e-8          # nPa: B[nT]^2 / (2 mu0) + N[cm^-3] k T[K]
    pdyn = 1.6726e-6 * N * V ** 2                       # nPa: m_p N V[km/s]^2
    lg = lambda x: np.log10(np.clip(x, 1e-3, None))     # noqa: E731
    out = []
    W = {"lpt": _Win(lg(pt)), "lpd": _Win(lg(pdyn)), "lN": _Win(lg(N)), "B": _Win(B)}
    m3 = {k: w.mean(a, 3) for k, w in W.items()}
    for k, lab in (("lpt", "logPt"), ("lpd", "logPdyn")):
        # relative (X3i): the level as deviation from its trailing 27-day mean, scale-free like log N
        out.append((m3[k] - W[k].mean(a, ROT) if relative else m3[k], f"{lab}_3h"))
        for h in (6, 12, 24):
            out.append((m3[k] - W[k].mean(a - h, 3), f"{lab}_rise{h}h"))
    out.append((m3["lpt"] - W["lpt"].mean(a, 168), "logPt_vs_7d"))
    for k, lab in (("lN", "logN"), ("B", "Bt")):
        for h in (6, 12, 24):
            out.append((m3[k] - W[k].mean(a - h, 3), f"{lab}_rise{h}h"))
    dn = m3["lN"] - W["lN"].mean(a - 12, 3)
    db = m3["B"] - W["B"].mean(a - 12, 3)
    out.append((np.clip(dn, 0, None) * np.clip(db, 0, None), "compress_12h"))
    return [(np.asarray(x, np.float32), n) for x, n in out]


def build(frame, cfg, positions=None):
    """positions (optional, 26 Oct): row indices of `frame` to use as issue times instead of every
    `issue_every_h` hours (swp.live builds one t0 at a time from a trailing slice). The frame must hold
    at least `first` rows before each position and `horizon_h` rows after it (NaN is fine)."""
    dcfg = cfg["dataset"]
    H, lag, every = dcfg["horizon_h"], dcfg["availability_lag_h"], dcfg["issue_every_h"]
    ch = channel_matrix(frame)
    T = len(frame)
    rel = dcfg.get("density_relative", False)
    if rel:
        # Exp X3i (26 Oct): the ACE RTSW density scale drifts by +-40 % across the years (OMNI comparison,
        # X10), so log N enters as its deviation from the trailing 27-day mean (rows <= t only): every
        # N feature (last value, 6 h means, one rotation before) and the NN channel become scale-free.
        ch[:, 1] = ch[:, 1] - _Win(ch[:, 1]).mean(np.arange(T), ROT)
    v = ch[:, 0]
    vf, vlast = causal_ffill(v, limit=72)
    filled = {c: causal_ffill(ch[:, j], limit=24)[0] for j, c in enumerate(CHANNELS)}
    W = {c: _Win(ch[:, j]) for j, c in enumerate(CHANNELS)}

    first = 2 * ROT + 24 + lag
    if positions is None:
        pos = np.arange(first, T - H, every)
    else:
        pos = np.asarray(positions, dtype=np.int64)
        if len(pos) and (pos.min() < first or pos.max() >= T - H):
            raise ValueError(f"positions must lie in [{first}, {T - H}); got {pos.min()}..{pos.max()}")
    a = pos - lag                                    # last usable row
    cols, names = [], []

    def add(x, name):
        cols.append(np.asarray(x, np.float32)); names.append(name)

    for h in range(48):                              # hourly speed, last 48 h
        add(vf[a - h], f"V_lag{h}")
    for i in range(28):                              # 6 h means, last 7 d
        add(W["V"].mean(a - 6 * i, 6), f"V_6h_mean_{i}")
    for c in ["N", "T", "Bt", "Bz"]:                 # other plasma/field channels
        add(filled[c][a], f"{c}_last")
        for i in range(8):
            add(W[c].mean(a - 6 * i, 6), f"{c}_6h_mean_{i}")
    add(W["Bz"].mean(a, 24), "Bz_24h_mean")
    for k in range(-24, 97):                         # speed one rotation before each target hour
        add(vf[pos + k - ROT], f"V_rot1_{k:+d}")
    for k in range(-24, 97, 6):                      # two rotations before (6 h means)
        add(W["V"].mean(pos + k - 2 * ROT + 3, 6), f"V_rot2_{k:+d}")
    for c in ["N", "Bt"]:
        for k in range(0, 73, 6):
            add(W[c].mean(pos + k - ROT + 3, 6), f"{c}_rot1_{k:+d}")
    add(W["V"].mean(a, 24), "V_mean_24h"); add(W["V"].std(a, 24), "V_std_24h")
    add(W["V"].mean(a, ROT), "V_mean_27d"); add(W["V"].std(a, ROT), "V_std_27d")
    add(W["V"].mean(a, 81 * 24), "V_mean_81d"); add(W["V"].mean(a, 365 * 24), "V_mean_365d")
    add(W["V"].frac_missing(a, 24), "V_missing_frac_24h")
    add(np.clip(a - vlast[a], 0, 999).astype(np.float32), "V_age_h")
    doy = frame.index[pos].dayofyear.to_numpy()
    add(np.sin(2 * np.pi * doy / 365.25), "doy_sin"); add(np.cos(2 * np.pi * doy / 365.25), "doy_cos")
    if "src_omni" in frame.columns:                  # Exp X10: 1 in the OMNI era (always 0 live)
        add(frame["src_omni"].to_numpy(np.float32)[a], "omni_era")
    if dcfg.get("compression", False):               # Exp X3h: "si los vientos solares empujan"
        for x, name in compression_features(frame, a, relative=rel):
            add(x, name)

    X = np.stack(cols, axis=1)
    Y = v[pos[:, None] + np.arange(1, H + 1)[None, :]]
    base = vf[a].copy()
    fallback = X[:, names.index("V_mean_27d")]
    base = np.where(np.isfinite(base), base, fallback)
    base = np.where(np.isfinite(base), base, 430.0).astype(np.float32)
    t0 = frame.index[pos].as_unit("ns")          # pandas 3 may use us/s resolution; store ns
    split = assign_splits(t0, cfg["splits"], H) if cfg.get("splits") else np.full(len(t0), -1, np.int8)
    extra = {}
    if cfg.get("surya"):                           # optional solar features from the Surya model
        from ..paths import RESULTS
        from . import surya
        Xs, ns, extra["surya"] = surya.build_features(t0.asi8, cfg["surya"], cfg["splits"]["train"][1], RESULTS)
        X, names = np.concatenate([X, Xs], axis=1), names + ns
    if cfg.get("aia"):                             # optional coronal-hole features (Exp X2/X3)
        from ..paths import DATA
        from . import aia
        Xa, na, extra["aia"] = aia.build_features(t0.asi8, cfg["aia"], DATA)
        X, names = np.concatenate([X, Xa], axis=1), names + na
    if cfg.get("solar_cycle"):                     # optional solar-cycle phase (monthly SSN / F10.7, trailing)
        from ..paths import DATA
        from . import solar_cycle
        Xc, nc, extra["solar_cycle"] = solar_cycle.build_features(t0.asi8, cfg["solar_cycle"], DATA)
        X, names = np.concatenate([X, Xc], axis=1), names + nc
    if cfg.get("cme"):                             # optional CME features (phase E: WSA-ENLIL runs of DONKI)
        from ..paths import DATA
        from . import cme as cme_feat
        Xe, ne, extra["cme"] = cme_feat.build_features(t0.asi8, cfg["cme"], DATA, runs=cfg["cme"].get("_runs"))
        X, names = np.concatenate([X, Xe], axis=1), names + ne
    if frame.attrs.get("omni_calibration"):
        extra["omni_calibration"] = frame.attrs["omni_calibration"]
    cfg = {k: ({kk: vv for kk, vv in v.items() if kk != "_runs"} if k == "cme" else v) for k, v in cfg.items()}
    meta = {"feature_names": names, "channels": CHANNELS, "frame_start": str(frame.index[0]),
            "n_hours": T, "horizon_h": H, "availability_lag_h": lag,
            "split_codes": SPLIT_CODES, "config": cfg, **extra}
    return {"X_tab": X, "Y": Y.astype(np.float32), "base": base, "pos": pos.astype(np.int64),
            "t0": t0.asi8.astype(np.int64), "split": split, "channels": ch}, meta


def save(ds, meta, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    for k, arr in ds.items():
        np.save(out / f"{k}.npy", arr)
    json.dump(meta, open(out / "meta.json", "w"), indent=1, default=str)


def load(out_dir, mmap=True):
    out = Path(out_dir)
    ds = {p.stem: np.load(p, mmap_mode="r" if mmap else None) for p in out.glob("*.npy")}
    return ds, json.load(open(out / "meta.json"))
