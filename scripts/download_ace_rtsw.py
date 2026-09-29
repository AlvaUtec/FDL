#!/usr/bin/env python3
"""Download NOAA ACE real-time hourly monthly archives (swepam + mag).

Run on an Engaging LOGIN node (compute nodes may lack internet); ~30 MB total.
    python scripts/download_ace_rtsw.py --start 2000-08 --end 2026-09
Existing files are skipped unless --overwrite (the current month is always refreshed).
"""
import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swp.data.ace_rtsw import download_month  # noqa: E402
from swp.paths import DATA  # noqa: E402


def months(a, b):
    y, m = a
    while (y, m) <= b:
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def main():
    now = datetime.now(timezone.utc)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2000-08")
    ap.add_argument("--end", default=f"{now:%Y-%m}")
    ap.add_argument("--products", nargs="+", default=["swepam", "mag"])
    ap.add_argument("--out", type=Path, default=DATA / "ace_rtsw_noaa")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    s = tuple(map(int, a.start.split("-")))
    e = tuple(map(int, a.end.split("-")))
    fails = []
    for y, m in months(s, e):
        for p in a.products:
            f = a.out / f"{y:04d}{m:02d}_ace_{p}_1h.txt"
            current = (y, m) == (now.year, now.month)
            if f.exists() and not (a.overwrite or current):
                continue
            try:
                download_month(y, m, p, a.out)
                print("ok  ", f.name)
            except Exception as exc:  # noqa: BLE001
                print("FAIL", f.name, exc)
                fails.append(f.name)
    print(f"done: {len(fails)} failures -> {a.out}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
