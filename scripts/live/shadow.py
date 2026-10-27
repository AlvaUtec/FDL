#!/usr/bin/env python3
"""Stage E (27 Oct): shadow run. Runs the live forecast (python -m swp.live.forecast, the same entry point the
container will call) for every 6-hourly issue time while the job lasts, exactly as the platform would, and
keeps every output for later scoring against the observed ACE hours (72 h later).

For each issue time t0 (00 / 06 / 12 / 18 UTC) the forecast runs twice:
  ontime   at t0 + --ontime-min (default 5 min), as the platform is expected to run it
  late     at t0 + --late-min (default 40 min): the same t0 fetched later. With the publication rules
           (ACE rows public by t0, rtsw minutes <= t0 - margin, images published by t0) both forecasts
           should be identical: any difference is information from after t0 leaking in.
At start it also runs the last cycle already passed ("catchup", fetched late).

    python scripts/live/shadow.py --hours 11.9 [--bundle $SWP_RESULTS/bundle/candidate_v2]
        [--rules '{"rtsw": {"margin_min": 15}}']
Output: $SWP_RESULTS/shadow/<t0>/<variant>/{forecast.json, diag.json, log.txt} and shadow/runs.csv (one row
per run: time, seconds, level, system, ACE gap, images, rtsw last hour, errors, leads 1/24/48/72).
"""
import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from swp.paths import RESULTS  # noqa: E402

DEFAULT_RULES = {"rtsw": {"margin_min": 15}}      # probe 26-27 Oct: rtsw minutes lag up to 13.6 min


def now():
    return pd.Timestamp.now(tz="UTC")


def run_one(t0, variant, a, out_root):
    d = out_root / t0.strftime("%Y%m%dT%H%MZ") / variant
    d.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "swp.live.forecast", "--t0", t0.strftime("%Y%m%dT%H%M%SZ"), "--bundle", a.bundle,
           "--work", str(d / "work"), "--out", str(d / "forecast.json"), "--diag", str(d / "diag.json"),
           "--rules", a.rules]
    started = now()
    t = time.time()
    with open(d / "log.txt", "w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT,
                            env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, timeout=a.timeout_min * 60).returncode
    sec = time.time() - t
    row = {"t0": t0.strftime("%Y-%m-%dT%H:%MZ"), "variant": variant, "started_utc": started.strftime("%Y-%m-%d %H:%M:%S"),
           "minutes_after_t0": round((started - t0).total_seconds() / 60, 1), "seconds": round(sec, 1), "rc": rc,
           "max_rss_mb_children": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024)}
    try:
        diag = json.loads((d / "diag.json").read_text())
        fc = json.loads((d / "forecast.json").read_text())["forecast_speed_kms"]
        rt = diag.get("rtsw", {})
        row.update(level=diag.get("level"), system=diag.get("system"), gap_h=diag.get("gap_h"),
                   last_row_published=diag.get("ace", {}).get("last_row_published"),
                   images=json.dumps(diag.get("images", {}).get("used")),
                   rtsw_last_hour_V=rt.get("last_hour_V"), rtsw_source=rt.get("last_hour_V_source"),
                   n_errors=len(diag.get("errors", [])),
                   errors=" | ".join(e.get("step", "") + ": " + e.get("error", "")[:80] if isinstance(e, dict) else str(e)[:80]
                                     for e in diag.get("errors", [])),
                   **{f"lead{k}": fc[k - 1] for k in (1, 6, 24, 48, 72)})
    except Exception as e:  # noqa: BLE001
        row["errors"] = f"no output: {type(e).__name__}: {e}"[:200]
    f = out_root / "runs.csv"
    pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)
    print(f"[shadow] {row['t0']} {variant:7s} +{row['minutes_after_t0']:5.1f} min: {row.get('level')} | "
          f"system {row.get('system')} | gap {row.get('gap_h')} h | {row['seconds']:.0f} s | errors {row.get('n_errors')} "
          f"| leads 1/24/72 {row.get('lead1')} / {row.get('lead24')} / {row.get('lead72')}", flush=True)
    return d


def compare(t0, out_root):
    """Ontime vs late forecast of the same t0: max |difference| (should be 0)."""
    base = out_root / t0.strftime("%Y%m%dT%H%MZ")
    try:
        a = json.loads((base / "ontime" / "forecast.json").read_text())["forecast_speed_kms"]
        b = json.loads((base / "late" / "forecast.json").read_text())["forecast_speed_kms"]
    except Exception:  # noqa: BLE001
        return
    diff = max(abs(x - y) for x, y in zip(a, b))
    print(f"[shadow] {t0:%Y-%m-%d %H:%M} ontime vs late: max |diff| {diff:.2f} km/s"
          + ("" if diff < 0.01 else "  <- different: check the diags (information after t0?)"), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=11.9)
    ap.add_argument("--bundle", default=str(RESULTS / "bundle" / "candidate_v2"))
    ap.add_argument("--rules", default=json.dumps(DEFAULT_RULES))
    ap.add_argument("--ontime-min", type=float, default=5)
    ap.add_argument("--late-min", type=float, default=40)
    ap.add_argument("--timeout-min", type=float, default=30)
    ap.add_argument("--no-catchup", action="store_true")
    ap.add_argument("--out", default=str(RESULTS / "shadow"))
    a = ap.parse_args()
    out_root = Path(a.out)
    out_root.mkdir(parents=True, exist_ok=True)
    end = now() + pd.Timedelta(hours=a.hours)
    print(f"[shadow] bundle {a.bundle} | rules {a.rules} | until {end:%Y-%m-%d %H:%M} UTC", flush=True)

    jobs = []                                   # (when, t0, variant)
    t = now().floor("h")
    last = t - pd.Timedelta(hours=t.hour % 6)
    if not a.no_catchup:
        jobs.append((now(), last, "catchup"))
    k = last + pd.Timedelta(hours=6)
    while k + pd.Timedelta(minutes=a.ontime_min) < end:
        jobs.append((k + pd.Timedelta(minutes=a.ontime_min), k, "ontime"))
        if k + pd.Timedelta(minutes=a.late_min) < end:
            jobs.append((k + pd.Timedelta(minutes=a.late_min), k, "late"))
        k += pd.Timedelta(hours=6)
    print("[shadow] plan: " + "; ".join(f"{v} {t0:%d %H:%M} at {w:%H:%M}" for w, t0, v in jobs), flush=True)
    for when, t0, variant in jobs:
        wait = (when - now()).total_seconds()
        if wait > 0:
            time.sleep(wait)
        if now() > end:
            break
        try:
            run_one(t0, variant, a, out_root)
        except Exception as e:  # noqa: BLE001
            print(f"[shadow] {t0} {variant}: FAILED {type(e).__name__}: {e}", flush=True)
        if variant == "late":
            compare(t0, out_root)
    print(f"[shadow] done -> {out_root / 'runs.csv'}", flush=True)


if __name__ == "__main__":
    main()
