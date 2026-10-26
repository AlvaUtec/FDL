#!/usr/bin/env python3
"""Task 30 / stage C1 (26 Oct): how fresh are the live ACE feeds, and what do they carry?

Every --every seconds for --hours hours, downloads and records:
  * SWPC rtsw_wind_1m.json and rtsw_mag_1m.json: all fields present, and per spacecraft (ACE, SOLAR1,
    IMAP...) the last minute, the last minute with a value in each numeric field, the 'active' flag and the
    lag of the last minute behind the clock. These feeds carry 1-minute data with a few minutes of delay.
  * sohoftp monthly hourly files (swepam + mag, the scored product): the :Issued: time, the last row and
    the last nominal (S = 0) row, and their lag behind the clock.
Once per hour (and at the start) it also keeps full copies of the four downloads, so C2 can rebuild the
partial last hour from the minutes published before each hour boundary and compare it with the hourly
value that sohoftp publishes later (and compare SOLAR1 with ACE).

Output in --out: polls.csv (one row per poll x product x source), snapshots/<UTC>_<product>.json.gz|.txt.gz,
and a summary printed at the end (lag percentiles per feed, fields, spacecraft).

    sbatch -p mit_normal -c 1 --mem=2G -t 12:00:00 -J rtsw-probe -o logs/%x_%j.out \
        --wrap 'python scripts/live/rtsw_probe.py --hours 11.5'
"""
import argparse
import gzip
import json
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from swp.data.ace_rtsw import BASE_URL, parse_rtsw_file  # noqa: E402
from swp.paths import RESULTS  # noqa: E402

SWPC = "https://services.swpc.noaa.gov/json/rtsw"


def get(url, timeout=30):
    t = time.time()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "fdl-swp-probe"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read(), time.time() - t, None
    except Exception as e:  # noqa: BLE001
        return getattr(e, "code", None), b"", time.time() - t, f"{type(e).__name__}: {e}"


def ts(s):
    if not s:
        return None
    t = pd.Timestamp(str(s))
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def rtsw_rows(name, data, now):
    js = json.loads(data)
    if js and isinstance(js[0], list):
        js = [dict(zip(js[0], r)) for r in js[1:]]
    fields = sorted({k for r in js for k in r})
    num = [k for k in fields if k not in ("time_tag", "source", "active") and
           any(isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool) for r in js)]
    out = []
    by = {}
    for r in js:
        by.setdefault(str(r.get("source")), []).append(r)
    for src, rs in sorted(by.items()):
        rs = sorted(rs, key=lambda r: str(r.get("time_tag")))
        last = ts(rs[-1].get("time_tag"))
        row = {"product": name, "source": src, "n": len(rs), "fields": " ".join(fields),
               "first": ts(rs[0].get("time_tag")), "last": last,
               "lag_min": (now - last).total_seconds() / 60 if last is not None else np.nan,
               "active_last": rs[-1].get("active"), "n_active": sum(1 for r in rs if r.get("active") in (True, 1, "true"))}
        for k in num:
            lv = next((r for r in reversed(rs) if isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)), None)
            t = ts(lv.get("time_tag")) if lv else None
            row[f"lag_min_{k}"] = (now - t).total_seconds() / 60 if t is not None else np.nan
        out.append(row)
    return out


def soho_rows(product, data, now):
    with tempfile.NamedTemporaryFile(suffix=".txt") as f:
        f.write(data)
        f.flush()
        df, issued = parse_rtsw_file(f.name, product)
    val = df.columns[2] if product == "swepam" else "Bt"      # Vp | Bt
    last = df.index.max() if len(df) else None
    lastv = df[val].last_valid_index() if len(df) else None
    return [{"product": f"sohoftp_{product}_1h", "source": "ACE", "n": len(df), "issued": issued,
             "issued_lag_min": (now - pd.Timestamp(issued)).total_seconds() / 60 if issued else np.nan,
             "last": last, "lag_min": (now - last).total_seconds() / 60 if last is not None else np.nan,
             "last_valid": lastv,
             "lag_min_valid": (now - lastv).total_seconds() / 60 if lastv is not None else np.nan}]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=11.5)
    ap.add_argument("--every", type=int, default=120, help="seconds between polls")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    start = datetime.now(timezone.utc)
    out = Path(a.out) if a.out else RESULTS / "rtsw_probe" / start.strftime("%Y%m%dT%H%MZ")
    (out / "snapshots").mkdir(parents=True, exist_ok=True)
    csv = out / "polls.csv"
    last_snap_hour = None
    print(f"probe -> {out}, every {a.every} s for {a.hours} h", flush=True)
    n_poll = 0
    while (datetime.now(timezone.utc) - start).total_seconds() < a.hours * 3600:
        t_poll = time.time()
        now = pd.Timestamp.now(tz="UTC")
        snap = last_snap_hour is None or now.floor("h") != last_snap_hour
        rows = []
        month = f"{now:%Y%m}"
        targets = [("rtsw_wind_1m", f"{SWPC}/rtsw_wind_1m.json"), ("rtsw_mag_1m", f"{SWPC}/rtsw_mag_1m.json"),
                   ("swepam", f"{BASE_URL}/{month}_ace_swepam_1h.txt"), ("mag", f"{BASE_URL}/{month}_ace_mag_1h.txt")]
        for name, url in targets:
            status, data, dt, err = get(url)
            base = {"poll_utc": now, "url": url, "http": status, "seconds": round(dt, 2), "bytes": len(data),
                    "error": err}
            try:
                rr = (rtsw_rows(name, data, now) if name.startswith("rtsw") else soho_rows(name, data, now)) if data else []
            except Exception as e:  # noqa: BLE001
                rr, base["error"] = [], f"parse {type(e).__name__}: {e}"
            rows += [{**base, **r} for r in rr] or [{**base, "product": name}]
            if snap and data:
                ext = "json" if name.startswith("rtsw") else "txt"
                with gzip.open(out / "snapshots" / f"{now:%Y%m%dT%H%M%SZ}_{name}.{ext}.gz", "wb") as g:
                    g.write(data)
        if snap:
            last_snap_hour = now.floor("h")
        pd.DataFrame(rows).to_csv(csv, mode="a", header=not csv.exists(), index=False)
        n_poll += 1
        if n_poll % 15 == 1:
            brief = ", ".join(f"{r.get('product')}/{r.get('source', '')}: lag {r.get('lag_min', np.nan):.1f} min"
                              for r in rows)
            print(f"{now:%Y-%m-%d %H:%M} {brief}", flush=True)
        time.sleep(max(0, a.every - (time.time() - t_poll)))

    df = pd.read_csv(csv)
    print(f"\n{n_poll} polls. Fields seen:")
    for p, g in df.groupby("product"):
        print(f"  {p}: {sorted(set(' '.join(g['fields'].dropna().astype(str)).split()))}")
    print("\nlag of the newest record behind the clock (min): p5 / median / p95 / max, and failed downloads")
    for (p, s), g in df.groupby(["product", "source"], dropna=False):
        q = g["lag_min"].quantile([0.05, 0.5, 0.95]).round(1).tolist()
        print(f"  {p:22s} {str(s):8s} {q} max {g['lag_min'].max():.1f}   errors {g['error'].notna().sum()}")
    lagcols = [c for c in df.columns if c.startswith("lag_min_")]
    if lagcols:
        print("\nper field (median / p95 lag of the last minute with a value):")
        for (p, s), g in df[df["product"].str.startswith("rtsw")].groupby(["product", "source"]):
            vals = {c[8:]: (round(float(g[c].median()), 1), round(float(g[c].quantile(0.95)), 1))
                    for c in lagcols if g[c].notna().any()}
            print(f"  {p} {s}: {vals}")
    soho = df[df["product"].str.startswith("sohoftp")]
    if len(soho) and "issued_lag_min" in soho:
        print("\nsohoftp hourly files: minutes since :Issued: / since the last nominal row (median, max), and the")
        print("minute of the hour at which a new :Issued: appeared:")
        for p, g in soho.groupby("product"):
            iss = pd.to_datetime(g["issued"], utc=True, errors="coerce").dropna().drop_duplicates()
            print(f"  {p}: issued lag {g['issued_lag_min'].median():.1f} / {g['issued_lag_min'].max():.1f}, "
                  f"last nominal row lag {g['lag_min_valid'].median():.1f} / {g['lag_min_valid'].max():.1f}; "
                  f"issue minutes {sorted(iss.dt.minute.unique().tolist())}")
    print("->", out)


if __name__ == "__main__":
    main()
