"""CME information for the forecast (phase E, 25 Nov): WSA-ENLIL+Cone runs of DONKI -> what is known at t0.

One set of functions for the offline features and for the live forecast (same arithmetic, same publication rule).
Only numpy and the standard library.

Source: https://ccmc.gsfc.nasa.gov/DONKI/WS/get/WSAEnlilSimulations (one record per run; runs are never revised:
all 6,719 of 2010-06 -> 2026-11 are version 1, unlike the CMEAnalysis table, where 16 % of the rows were edited).
Each run carries the cone parameters it was run with (cmeInputs: speed, half angle, direction), its
modelCompletionTime and, when the modelled shock reaches Earth, estimatedShockArrivalTime (isEarthGB = glancing
blow, isEarthMinorImpact = minor impact).

Publication rule: a run exists for t0 when modelCompletionTime + margin <= t0 (margin: the delay between the end
of the run and its entry in DONKI, measured in phase_e_audit.py; the same margin offline and live, so a forecast
re-run later gives the same numbers). Fields added after the fact (cmeInputs[].ipsList, the observed shocks) are
never read.

What is known at t0: the runs are taken newest first and each CME belongs to its newest run; a run counts when it
is the newest one for at least one of its CMEs (so an older run of the same CME is superseded, also when the newer
run no longer reaches Earth). The runs that count and have an Earth arrival are the active arrivals.
"""
import datetime as dt

import numpy as np

HOUR_NS = 3600 * 10**9
MARGIN_H = 6.0                    # publication margin (h); see phase_e_audit.py
PLATEAU_H = 24.0                  # kernel: full weight during the 24 h after the arrival ...
TAIL_H = 24.0                     # ... then a linear tail of 24 h
LOOKBACK_H = PLATEAU_H + TAIL_H   # an arrival older than this no longer touches any lead
SIGMAS = (12.0, 18.0, 24.0)       # width of the rise before the predicted arrival (its timing error), h
WINDOW_D = 10.0                   # only the runs completed in [t0 - 10 d, t0] are read (what the live call downloads)


def _ns(s):
    """'2025-09-05T16:13Z' -> int64 ns since the epoch (UTC); None stays None."""
    if not s:
        return None
    t = dt.datetime.strptime(s[:16], "%Y-%m-%dT%H:%M").replace(tzinfo=dt.timezone.utc)
    return int(t.timestamp()) * 10**9


def parse_enlil(records):
    """DONKI WSAEnlilSimulations records -> list of runs (dicts), one per simulationID, sorted by completion.
    Runs without completion time or without CME inputs are dropped (nothing to attribute them to)."""
    runs = {}
    for x in records or []:
        try:
            done = _ns(x.get("modelCompletionTime"))
            inputs = x.get("cmeInputs") or []
            if done is None or not inputs:
                continue
            speeds = [float(i["speed"]) for i in inputs if i.get("speed") is not None]
            halfs = [float(i["halfAngle"]) for i in inputs if i.get("halfAngle") is not None]
            kp = x.get("kp_90")
            runs[str(x.get("simulationID"))] = {
                "id": str(x.get("simulationID")), "done": done, "arrival": _ns(x.get("estimatedShockArrivalTime")),
                "gb": bool(x.get("isEarthGB")), "minor": bool(x.get("isEarthMinorImpact")),
                "v": max(speeds) if speeds else np.nan, "half": max(halfs) if halfs else np.nan,
                "kp90": float(kp) if kp is not None else np.nan, "n_cme": len(inputs),
                "cmes": tuple(sorted(str(i.get("CMEID")) for i in inputs))}
        except (TypeError, ValueError, KeyError, AttributeError):
            continue                                    # a malformed record is not a reason to fail a forecast
    return sorted(runs.values(), key=lambda r: (r["done"], r["id"]))


def active(t0_ns, runs, margin_h=MARGIN_H, horizon_h=72, sigma_max=max(SIGMAS), window_d=WINDOW_D):
    """The Earth arrivals known at t0 that can touch one of the leads: [{arrival, v, gb, minor, kp90, half, id,
    done}], sorted by arrival. runs: parse_enlil(...)."""
    cut = t0_ns - int(round(margin_h * HOUR_NS))
    lo = t0_ns + HOUR_NS - int(LOOKBACK_H * HOUR_NS)
    hi = t0_ns + int((horizon_h + sigma_max) * HOUR_NS)
    first = t0_ns - int(window_d * 24 * HOUR_NS)
    claimed, out = set(), []
    for r in sorted((r for r in runs if first <= r["done"] <= cut), key=lambda r: (r["done"], r["id"]), reverse=True):
        if all(c in claimed for c in r["cmes"]):
            continue                                    # every CME of this run has a newer run
        claimed.update(r["cmes"])
        if r["arrival"] is not None and lo <= r["arrival"] <= hi:
            out.append(r)
    return sorted(out, key=lambda r: (r["arrival"], r["id"]))


def kernel(d_h, sigma):
    """Weight of an arrival for a target hour d_h hours after the predicted arrival: 0 before -sigma, linear rise
    to 1 at the arrival, 1 for PLATEAU_H, linear tail to 0 after TAIL_H more."""
    d = np.asarray(d_h, np.float64)
    rise = np.clip((d + sigma) / sigma, 0.0, 1.0)
    tail = np.clip((PLATEAU_H + TAIL_H - d) / TAIL_H, 0.0, 1.0)
    return np.minimum(rise, tail)


def near(runs, dones, t0_ns, window_d=WINDOW_D):
    """The slice of the (completion-sorted) runs that active() can use at t0: a shortcut for long offline loops.
    dones = np.array([r["done"] for r in runs])."""
    return runs[int(np.searchsorted(dones, t0_ns - int(window_d * 24 * HOUR_NS), "left")):
                int(np.searchsorted(dones, t0_ns, "right"))]


def lead_offsets(t0_ns, arrivals, H=72):
    """(n_arrivals, H) hours from each predicted arrival to each target hour t0 + lead."""
    tau = t0_ns + np.arange(1, H + 1, dtype=np.int64) * HOUR_NS
    arr = np.asarray([a["arrival"] for a in arrivals], np.int64).reshape(-1, 1)
    return (tau[None, :] - arr) / HOUR_NS


def features(t0_ns, runs, H=72, sigmas=SIGMAS, margin_h=MARGIN_H):
    """Per-lead CME features of one issue time -> {name: (H,) float64}; all zeros (dt = 96) without arrivals.
      k<s>      sum over the active arrivals of kernel(tau - arrival; sigma = s)
      kv<s>     the same sum weighted by the cone speed of the run (km/s)
      kd<s>     the same sum for the direct hits only (not glancing blow, not minor impact)
      dt        hours from the target hour to the nearest predicted arrival (clipped to [-96, 96]; 96 if none)
      n         number of active arrivals (the same for every lead)
      vmax      fastest cone speed among them (0 if none)
      kp        largest Kp estimate (90 deg clock angle) among them (0 if none or not given)"""
    act = active(t0_ns, runs, margin_h, H, max(sigmas))
    out = {f"{p}{int(s)}": np.zeros(H) for s in sigmas for p in ("k", "kv", "kd")}
    out.update(dt=np.full(H, 96.0), n=np.full(H, float(len(act))), vmax=np.zeros(H), kp=np.zeros(H))
    if not act:
        return out, act
    d = lead_offsets(t0_ns, act, H)
    v = np.nan_to_num(np.asarray([a["v"] for a in act], np.float64), nan=0.0)
    direct = np.asarray([not (a["gb"] or a["minor"]) for a in act], np.float64)
    for s in sigmas:
        K = kernel(d, s)
        out[f"k{int(s)}"] = K.sum(0)
        out[f"kv{int(s)}"] = (K * v[:, None]).sum(0)
        out[f"kd{int(s)}"] = (K * direct[:, None]).sum(0)
    out["dt"] = np.clip(d[np.abs(d).argmin(0), np.arange(H)], -96.0, 96.0)
    out["vmax"] = np.full(H, float(v.max()))
    out["kp"] = np.full(H, float(np.nanmax([a["kp90"] for a in act] + [0.0])))
    return out, act


FEATURE_NAMES = tuple(f"{p}{int(s)}" for s in SIGMAS for p in ("k", "kv", "kd")) + ("dt", "n", "vmax", "kp")
