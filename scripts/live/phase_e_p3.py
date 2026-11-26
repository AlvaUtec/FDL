#!/usr/bin/env python3
"""P3 of 26 Nov (plan_semana section 9): D-E6 extended beyond the stored predictions (which end at t0 2026-09-26
12:00) with the LIVE path of forecast.py, issue time by issue time. Informative, same alarm as D-E6: the bundle
with the CME expert worse than without it by more than +0.5 % of the official score of the window.

  run    for every 6-hourly issue time of [--from, --to] (slice --task of --of): forecast(source="live") with the
         `_cme` bundle, every HTTP answer kept in memory, then the same forecast with rules cme = null served from
         those answers (so both see exactly the same inputs). One file per issue time, <out>/t0/<t0>.json; an
         issue time already done is skipped (safe to requeue). DONKI is asked as it is today (the runs are not
         revised; a run entered late in DONKI is there today and was not at t0: informative).
  score  the forecasts against the ACE SWEPAM 1-hour speed of sohoftp downloaded now (status 0 = the scored target;
         target hour of lead k = t0 + k h, as scripts/live/shadow_score.py), on the pairs observed so far.

    python scripts/live/phase_e_p3.py run --bundle B_cme --rules-file submission/rules.json --task 0 --of 8
    python scripts/live/phase_e_p3.py score
Output: $SWP_RESULTS/phase_e/p3/{t0/*.json, p3_series.csv, p3_blocks.csv, p3.json}
"""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from swp.paths import RESULTS  # noqa: E402

H = 72
FROM = "2026-09-26T18:00:00Z"          # the first issue time after the stored predictions
ALARM = 0.5


def issue_times(t_from, t_to):
    a = pd.Timestamp(t_from).tz_convert("UTC").ceil("6h")
    b = (pd.Timestamp.now(tz="UTC") if t_to == "latest" else pd.Timestamp(t_to).tz_convert("UTC")).floor("6h")
    return pd.date_range(a, b, freq="6h")


def run(a):
    os.environ["SWP_KMUNET"] = str(Path(a.bundle) / "unet" / "unet.pt")
    from swp.live import forecast as F
    out = Path(a.out) / "t0"
    out.mkdir(parents=True, exist_ok=True)
    bundle = F.Bundle(a.bundle)
    if not bundle.rules.get("cme"):
        raise SystemExit(f"{a.bundle}: the bundle rules have no \"cme\"")
    rules = json.loads(Path(a.rules_file).read_text()) if a.rules_file else {}
    T = issue_times(a.t_from, a.t_to)[a.task::a.of]
    print(f"task {a.task}/{a.of}: {len(T)} issue times {T[0] if len(T) else '-'} -> {T[-1] if len(T) else '-'}; "
          f"rules {rules}; cme {json.dumps(bundle.rules['cme'])}", flush=True)
    ace = {}                                             # the monthly ACE files, shared by the issue times of the task
    for t0 in T:
        name = t0.strftime("%Y%m%dT%H%M%SZ")
        f = out / f"{name}.json"
        if f.exists():
            continue
        cache = {}

        def get(url):
            c = ace if "_ace_" in url else cache
            if url not in c:
                try:
                    c[url] = F.default_get(url)
                except Exception as e:  # noqa: BLE001
                    c[url] = e
            if isinstance(c[url], Exception):
                raise c[url]
            return c[url]

        res = {"t0": name}
        try:
            for key, r in (("cme", rules), ("base", {**rules, "cme": None})):
                t = time.time()
                with tempfile.TemporaryDirectory(prefix="p3_") as work:
                    y, d = F.forecast(name, bundle, work, rules_override=r, get=get)
                res[key] = {"y": [float(v) for v in y], "level": d.get("level"), "system": d.get("system"),
                            "gap_h": d.get("gap_h"), "errors": [e.get("step") for e in d.get("errors", []) if isinstance(e, dict)],
                            "seconds": round(time.time() - t, 1)}
                if key == "cme":
                    c = d.get("cme") or {}
                    res["donki"] = {k: c.get(k) for k in ("n_records", "n_runs", "seconds", "sha256", "max_shift_kms")}
                    res["donki"]["arrivals"] = [x.get("id") for x in c.get("arrivals", [])]
                    res["donki"]["error"] = next((e.get("error") for e in d.get("errors", [])
                                                  if isinstance(e, dict) and e.get("step") == "cme"), None)
            res["urls"] = len(cache)
            res["url_errors"] = int(sum(isinstance(v, Exception) for v in cache.values()))
        except Exception as e:  # noqa: BLE001
            res["failed"] = f"{type(e).__name__}: {e}"[:300]
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, default=str))
        tmp.replace(f)
        c, b = res.get("cme", {}), res.get("base", {})
        shift = float(np.max(np.asarray(c["y"]) - np.asarray(b["y"]))) if c and b else float("nan")
        print(f"{name} | {c.get('level')} | gap {c.get('gap_h')} h | {c.get('seconds')} + {b.get('seconds')} s | "
              f"errors {c.get('errors')} | arrivals {res.get('donki', {}).get('arrivals')} | max shift {shift:.2f} km/s"
              + (f" | FAILED {res['failed']}" if "failed" in res else ""), flush=True)


def observed(months, work, status_max):
    from swp.data.ace_rtsw import BASE_URL, parse_rtsw_file
    from swp.live.ace import _get
    parts = []
    for m in months:
        name = f"{m.year:04d}{m.month:02d}_ace_swepam_1h.txt"
        p = work / f"s{status_max}_{name}"
        p.write_bytes(_get(f"{BASE_URL}/{name}"))        # rewritten every hour at the source: never a cached copy
        df, _ = parse_rtsw_file(p, "swepam", status_max)
        parts.append(df["Vp"])
    s = pd.concat(parts).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    s.index = pd.DatetimeIndex(s.index).tz_convert("UTC")
    return s.asfreq("1h")


def pair_scores(Y, Pb, Pc):
    """Official score (and plain RMSE, bias) of base and cme on the pairs where the three are finite."""
    from swp.eval import metrics as M
    ok = np.isfinite(Y) & np.isfinite(Pb) & np.isfinite(Pc)
    Yc = np.where(ok, Y, np.nan)
    out = {"n_t0": int(ok.any(1).sum()), "n_pairs": int(ok.sum())}
    for k, P in (("base", Pb), ("cme", Pc)):
        e = (P - Y)[ok]
        out[k] = {"score": M.official_score(Yc, np.nan_to_num(P)) if ok.any() else float("nan"),
                  "rmse": float(np.sqrt((e ** 2).mean())) if ok.any() else float("nan"),
                  "bias": float(e.mean()) if ok.any() else float("nan")}
    rel = lambda k: 100 * (out["cme"][k] / out["base"][k] - 1) if out["base"][k] > 0 else float("nan")  # noqa: E731
    out["score_%"], out["rmse_%"] = rel("score"), rel("rmse")
    return out


def score(a):
    out = Path(a.out)
    files = sorted((out / "t0").glob("*.json"))
    R = [json.loads(f.read_text()) for f in files]
    good = [r for r in R if "cme" in r and "base" in r and "failed" not in r]
    print(f"{len(R)} issue times with a file, {len(good)} with both forecasts; failed: {[r['t0'] for r in R if r not in good][:20]}")
    if not good:
        raise SystemExit("nothing to score")
    T = pd.DatetimeIndex(pd.to_datetime([r["t0"] for r in good], format="%Y%m%dT%H%M%SZ", utc=True))
    Pc = np.asarray([r["cme"]["y"] for r in good], float)
    Pb = np.asarray([r["base"]["y"] for r in good], float)
    system = np.asarray([str(r["cme"]["system"]) for r in good])
    level = pd.Series([str(r["cme"]["level"]) for r in good])
    shift = (Pc - Pb).max(1)
    print(f"issue times {T.min()} -> {T.max()}")
    print("levels (bundle with cme):")
    print(level.value_counts().to_string())
    cme_err = [r["t0"] for r in good if "cme" in r["cme"]["errors"]]
    print(f"cme errors (DONKI failed): {len(cme_err)} {cme_err[:10]} | issue times with a shift > 0: {int((shift > 0).sum())}, "
          f"largest shift {shift.max():.1f} km/s | forecast ever lowered: {bool(((Pc - Pb) < -1e-9).any())} | "
          f"issue times not in the system cand with a shift: {int(((system != 'cand') & (shift != 0)).sum())}")
    secs = np.asarray([r["cme"]["seconds"] for r in good], float)
    dk = np.asarray([x for x in (r.get("donki", {}).get("seconds") for r in good) if x is not None] or [np.nan], float)
    print(f"seconds per live forecast: median {np.median(secs):.0f}, max {secs.max():.0f}; DONKI call ({len(dk)}): median "
          f"{np.median(dk):.2f} s, max {dk.max():.2f} s")
    work = out / "ace"
    work.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now(tz="UTC")
    months = pd.period_range(T.min().tz_localize(None).to_period("M"), now.tz_localize(None).to_period("M"), freq="M")
    obs = {k: observed(months, work, sm) for k, sm in (("y0", 0), ("y8", 8))}
    print(f"observed ACE (status 0) up to {obs['y0'].last_valid_index()}, downloaded {now:%Y-%m-%d %H:%M} UTC")
    tau = (T.as_unit("ns").asi8[:, None] + np.arange(1, H + 1)[None, :] * 3600 * 10**9).ravel()
    tt = pd.DatetimeIndex(tau, tz="UTC")
    Y = {k: s.reindex(tt).to_numpy(float).reshape(len(T), H) for k, s in obs.items()}
    res = {"from": str(T.min()), "to": str(T.max()), "n_files": len(R), "alarm_%": ALARM}
    print(f"\n{'=' * 20} P3: bundle with the CME expert vs the same forecast without it (live path) {'=' * 20}")
    for k in ("y0", "y8"):
        s = pair_scores(Y[k], Pb, Pc)
        res[k] = s
        print(f"{k}: {s['n_t0']} issue times, {s['n_pairs']} pairs | official score {s['base']['score']:.3f} -> "
              f"{s['cme']['score']:.3f} ({s['score_%']:+.2f} %) | plain RMSE {s['base']['rmse']:.2f} -> {s['cme']['rmse']:.2f} "
              f"({s['rmse_%']:+.2f} %) | bias {s['base']['bias']:+.1f} -> {s['cme']['bias']:+.1f} km/s")
    alarm = bool(res["y0"]["score_%"] > ALARM)
    res["alarm"] = alarm
    print(f"ALARM (y0, worse than +{ALARM} %): {'YES' if alarm else 'no'}")
    rows = []
    b = ((T - T.min()).days // 30).to_numpy()
    for i in np.unique(b):
        m = b == i
        s = pair_scores(Y["y0"][m], Pb[m], Pc[m])
        if s["n_pairs"] >= 72:
            rows.append({"block_start": str(T[m].min())[:10], "n_t0": s["n_t0"], "n_pairs": s["n_pairs"],
                         "t0_with_shift": int((shift[m] > 0).sum()), "base": s["base"]["score"], "cme": s["cme"]["score"],
                         "score_%": s["score_%"], "rmse_%": s["rmse_%"], "bias_base": s["base"]["bias"], "bias_cme": s["cme"]["bias"]})
    B = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print("\nblocks of 30 days (y0):")
    print(B.round(3).to_string(index=False))
    act = shift > 0
    if act.any() and (~act).any():
        s = pair_scores(Y["y0"][act], Pb[act], Pc[act])
        res["with_shift"] = s
        print(f"\nonly the {int(act.sum())} issue times with a shift (y0): {s['base']['score']:.3f} -> {s['cme']['score']:.3f} "
              f"({s['score_%']:+.2f} %), plain RMSE {s['rmse_%']:+.2f} %, bias {s['base']['bias']:+.1f} -> {s['cme']['bias']:+.1f}")
    B.to_csv(out / "p3_blocks.csv", index=False)
    pd.DataFrame({"t0": T, "system": system, "level": level, "max_shift": shift}).to_csv(out / "p3_series.csv", index=False)
    (out / "p3.json").write_text(json.dumps(res, indent=1, default=str))
    print("\n->", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["run", "score"])
    ap.add_argument("--bundle", default=str(RESULTS / "bundle" / "candidate_v5avg_r26_mix_lag7_cme"))
    ap.add_argument("--rules-file", default=None)
    ap.add_argument("--out", default=str(RESULTS / "phase_e" / "p3"))
    ap.add_argument("--from", dest="t_from", default=FROM)
    ap.add_argument("--to", dest="t_to", default="latest")
    ap.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--of", type=int, default=1)
    a = ap.parse_args()
    run(a) if a.mode == "run" else score(a)


if __name__ == "__main__":
    main()
