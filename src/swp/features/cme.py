"""CME features for the models (phase E, levels L2 / L3; 25 Nov): what DONKI's WSA-ENLIL runs said at t0.

The per-lead arrays of swp.live.cme.features (the function the live forecast also calls) sampled every 6 h of lead,
one row per issue time. Groups (config cme.groups; D-E4 ablation of plan_semana section 3.5):
  k      cme_k<sigma>_+<lead>     kernel sum of the active Earth arrivals, sigma 12 / 18 / 24 h, leads 6, 12, .., 72
  kv     cme_kv<sigma>_+<lead>    the same weighted by the cone speed of the run / 1000
  rest   cme_kd<sigma>_+<lead>    direct hits only; cme_dt (hours from t0 to the nearest predicted arrival, 0 if
                                  none), cme_n, cme_vmax (/ 1000), cme_kp
  cme_era                         1 from cme.start on (always 1 live), 0 before: there the features are all 0
                                  because DONKI did not show the runs yet (2010-2012 were entered years later), not
                                  because there were no CMEs.
Publication rule and newest-run-per-CME logic: swp.live.cme.active (margin cme.margin_h, default 6 h).
"""
import json
from pathlib import Path

import numpy as np

from ..live import cme as C

LEADS = tuple(range(6, 73, 6))
GROUPS = ("k", "kv", "rest")


def names_of(groups=GROUPS):
    out = []
    for g, p in (("k", "k"), ("kv", "kv"), ("rest", "kd")):
        if g in groups:
            out += [f"cme_{p}{int(s)}_+{l}" for s in C.SIGMAS for l in LEADS]
    if "rest" in groups:
        out += ["cme_dt", "cme_n", "cme_vmax", "cme_kp"]
    return out + ["cme_era"]


def load_runs(data_root, sub="donki"):
    recs = []
    for f in sorted((Path(data_root) / sub / "raw" / "enlil").glob("*.json")):
        recs += json.loads(f.read_bytes())
    if not recs:
        raise FileNotFoundError(f"no WSA-ENLIL lists under {Path(data_root) / sub} (scripts/live/donki_fetch.py --what lists)")
    return C.parse_enlil(recs)


def row(t0_ns, runs, groups=GROUPS, margin_h=C.MARGIN_H):
    """The feature row of one issue time (era = 1). runs: the runs that may be used (C.near or the live download)."""
    f, act = C.features(int(t0_ns), runs, margin_h=margin_h)
    idx = np.asarray(LEADS) - 1
    out = []
    for g, p, scale in (("k", "k", 1.0), ("kv", "kv", 1e-3), ("rest", "kd", 1.0)):
        if g in groups:
            for s in C.SIGMAS:
                out.append(f[f"{p}{int(s)}"][idx] * scale)
    if "rest" in groups:
        d = [(a["arrival"] - int(t0_ns)) / C.HOUR_NS for a in act]
        dt = float(np.clip(min(d, key=abs), -96.0, 96.0)) if d else 0.0
        out.append(np.asarray([dt, f["n"][0], f["vmax"][0] * 1e-3, f["kp"][0]]))
    out.append(np.ones(1))
    return np.concatenate(out).astype(np.float32)


def build_features(t0_ns, ccfg, data_root, runs=None):
    """t0_ns: int64 ns issue times -> (X (N, F) float32, names, info). Before ccfg["start"] every column is 0."""
    groups = tuple(ccfg.get("groups", GROUPS))
    margin = float(ccfg.get("margin_h", C.MARGIN_H))
    names = names_of(groups)
    runs = load_runs(data_root, ccfg.get("dir", "donki")) if runs is None else runs
    dones = np.asarray([r["done"] for r in runs], np.int64)
    t0_ns = np.asarray(t0_ns, np.int64)
    start = int(np.datetime64(ccfg.get("start", "2013-01-01"), "ns").astype(np.int64))
    X = np.zeros((len(t0_ns), len(names)), np.float32)
    n_act = 0
    for i in np.flatnonzero(t0_ns >= start):
        near = C.near(runs, dones, int(t0_ns[i]))
        if near:
            X[i] = row(t0_ns[i], near, groups, margin)
            n_act += bool(X[i, :-1].any())
        else:
            X[i, -1] = 1.0
    info = {"groups": list(groups), "margin_h": margin, "start": str(ccfg.get("start", "2013-01-01")), "n_runs": len(runs),
            "issue_times_in_era": int((t0_ns >= start).sum()), "issue_times_with_signal": int(n_act)}
    return X, names, info
