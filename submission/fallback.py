#!/usr/bin/env python3
"""Safety net for run.sh (standard library only: it must work even if the model stack is broken).

    fallback.py check   <forecast.json> <T0>            exit 0 if the file is a valid forecast for T0
    fallback.py write   <forecast.json> <T0> [ace_dir]  persistence of the last valid ACE speed, else 420
    fallback.py summary <diag.json>                     one-line summary of swp.live.forecast's diag

Persistence uses the NOAA monthly ACE/SWEPAM 1-hour files the model already downloaded to ace_dir,
with the same publication rule as the model (row t usable if t + 77 min <= t0), status <= 8,
speed within 200-1500 km/s, and at most 72 h old.
"""
import glob
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone

H = 72
CONSTANT = 420.0
PUB_DELAY_MIN = 77
STATUS_MAX = 8
MAX_AGE_H = 72
CLIP = (200.0, 1500.0)


def parse_t0(s):
    return datetime.strptime(s, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def check(path, t0s):
    t0 = parse_t0(t0s)
    try:
        with open(path) as f:
            obj = json.load(f)
        v = obj["forecast_speed_kms"]
        ok = (isinstance(v, list) and len(v) == H
              and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                      and 0.0 <= x <= 10000.0 for x in v)
              and obj.get("t0") == iso(t0) and obj.get("valid_from") == iso(t0 + timedelta(hours=1))
              and os.path.getsize(path) <= 1048576)
    except Exception as e:  # noqa: BLE001
        print(f"[check] invalid {path}: {type(e).__name__}: {e}")
        return 1
    print(f"[check] {'ok' if ok else 'INVALID'}: {path}")
    return 0 if ok else 1


def last_speed(ace_dir, t0):
    """(time, speed) of the last usable hourly speed in the downloaded swepam files, or None."""
    best = None
    for p in sorted(glob.glob(os.path.join(ace_dir or "", "*_ace_swepam_1h.txt"))):
        try:
            lines = open(p, errors="replace").read().splitlines()
        except OSError:
            continue
        for line in lines:
            if not line[:1].isdigit():
                continue
            f = line.split()
            if len(f) < 9:
                continue
            try:
                t = datetime(int(f[0]), int(f[1]), int(f[2]), int(f[3][:2]), int(f[3][2:4]), tzinfo=timezone.utc)
                status, speed = int(f[6]), float(f[8])
            except ValueError:
                continue
            if (status <= STATUS_MAX and CLIP[0] <= speed <= CLIP[1]
                    and t + timedelta(minutes=PUB_DELAY_MIN) <= t0 and t >= t0 - timedelta(hours=MAX_AGE_H)):
                if best is None or t > best[0]:
                    best = (t, speed)
    return best


def write(path, t0s, ace_dir=None):
    t0 = parse_t0(t0s)
    best = None
    try:
        best = last_speed(ace_dir, t0)
    except Exception as e:  # noqa: BLE001
        print(f"[fallback] persistence failed: {type(e).__name__}: {e}")
    v = best[1] if best else CONSTANT
    obj = {"t0": iso(t0), "valid_from": iso(t0 + timedelta(hours=1)), "forecast_speed_kms": [round(v, 2)] * H}
    with open(path, "w") as f:
        json.dump(obj, f)
    print(f"[fallback] wrote {'persistence ' + str(v) + ' km/s (row ' + iso(best[0]) + ')' if best else 'constant 420 km/s'}")
    return 0


def summary(path):
    try:
        with open(path) as f:
            d = json.load(f)
    except Exception as e:  # noqa: BLE001
        print(f"[diag] no diag: {type(e).__name__}")
        return 0
    errs = [e.get("step", "?") if isinstance(e, dict) else str(e)[:80] for e in d.get("errors", [])]
    print(f"[diag] level={d.get('level')} system={d.get('system')} gap_h={d.get('gap_h')} "
          f"seconds={d.get('seconds')} errors={len(errs)} {errs}")
    img, net = d.get("images") or {}, d.get("image_net") or {}
    print(f"[diag] images used={img.get('used')} shift_h={img.get('shift_h')} "
          f"img_finite={img.get('image_features_finite')} hmi_finite={img.get('hmi_features_finite')} | "
          f"jsoc1 down={net.get('down')} requests={net.get('requests')} seconds={net.get('seconds')}")
    c = d.get("cme")
    if isinstance(c, dict):
        print(f"[diag] cme seconds={c.get('seconds')} bytes={c.get('bytes')} sha256={str(c.get('sha256'))[:16]} "
              f"downloaded={c.get('downloaded_utc')} records={c.get('n_records')} runs={c.get('n_runs')} "
              f"arrivals={len(c.get('arrivals') or [])} max_shift_kms={c.get('max_shift_kms')}")
    elif "cme" in errs:
        print("[diag] cme FAILED -> forecast without the CME expert (see errors)")
    return 0


def main(argv):
    if len(argv) >= 3 and argv[0] == "check":
        return check(argv[1], argv[2])
    if len(argv) >= 3 and argv[0] == "write":
        return write(argv[1], argv[2], argv[3] if len(argv) > 3 else None)
    if len(argv) >= 2 and argv[0] == "summary":
        return summary(argv[1])
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
