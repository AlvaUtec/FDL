#!/usr/bin/env python3
"""Exp X1 - download AIA synoptic 1024^2 FITS from JSOC (the same product the live container uses).

For every day and target time (default 05:40, 11:40, 17:40, 23:40 UT, i.e. ~20 min before each
Benchlab issue time, matching the ~16-20 min latency of the live NRT feed) and every wavelength,
pick the image closest to the target with T in [target - 60 min, target + 10 min] from the final
synoptic archive (2-min cadence, ~8 days behind) and, for the most recent days, from the NRT tree.
`--waves hmi` fetches the hourly 1k HMI line-of-sight magnetograms (data/hmi/fits) the same way.

    python scripts/aia/download_synoptic.py --year 2015                 # one year (Slurm array task)
    python scripts/aia/download_synoptic.py --start 2026-10-01 --end 2026-10-19
    python scripts/aia/download_synoptic.py --summary                   # coverage of what is on disk

Output ($SWP_DATA/aia_synoptic by default):
    <wave>/<YYYY>/AIAyyyymmdd_hhmm[ss]_<wave>.fits
    index/index_<YYYY>.csv   target_utc, wave, file, t_obs, quality, exptime, bytes, tree, status
Resumable: files already on disk are skipped. Stdlib only; polite to JSOC (few threads, retries
with backoff on 503).
"""
import argparse
import csv
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

UA = "FDL-Benchlab-AIA-X1/1.0 (python-urllib)"
FIRST_DAY = datetime(2010, 5, 13, tzinfo=timezone.utc)
_NAME = re.compile(r'href="(AIA(\d{8})_(\d{4}|\d{6})_(\d{4})\.fits)"')
_HMI = re.compile(r'href="(hmi\.M_720s(?:_nrt)?\.(\d{8})_(\d{6})_TAI\.fits)"')   # 1k magnetograms, hourly
_CARD = {k: re.compile(rb"%s\s*=\s*'?([^'/]+?)'?\s*(?:/|\s{2,})" % k.encode())
         for k in ("T_OBS", "T_REC", "QUALITY", "EXPTIME", "WAVELNTH")}
FIELDS = ["target_utc", "wave", "file", "t_obs", "quality", "exptime", "bytes", "tree", "status"]
_lock = threading.Lock()


def http(url, timeout=60, tries=5):
    """GET with retries on 5xx / network errors. Returns (status, bytes)."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            if e.code < 500:
                return e.code, b""
            err = e.code
        except Exception as e:  # noqa: BLE001
            err = type(e).__name__
        time.sleep(min(60, 2 ** (k + 1)))
    return err, b""


_list_cache = {}


def list_dir(url):
    """{(datetime, wave): filename} for one hour directory (cached)."""
    with _lock:
        if url in _list_cache:
            return _list_cache[url]
    st, data = http(url)
    out = {}
    if st == 200:
        txt = data.decode("utf-8", "replace")
        for name, ymd, hms, wave in _NAME.findall(txt):
            hms = hms + "00" if len(hms) == 4 else hms
            t = datetime.strptime(ymd + hms, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            out[(t, int(wave))] = name
        for name, ymd, hms in _HMI.findall(txt):           # TAI is UTC + 37 s: negligible here
            t = datetime.strptime(ymd + hms, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            if (t, "hmi") not in out or "_nrt" in out[(t, "hmi")]:
                out[(t, "hmi")] = name                     # prefer the definitive series
    with _lock:
        _list_cache[url] = (st, out)
    return st, out


def header(data):
    h = data[:40000]
    vals = {}
    for k, rx in _CARD.items():
        m = rx.search(h)
        vals[k] = m.group(1).decode(errors="replace").strip() if m else ""
    return vals


def candidates(host, target, wave, recent):
    """Closest image to `target` within [-60, +10] min, from the final tree, else NRT (recent days)."""
    lo, hi = target - timedelta(minutes=60), target + timedelta(minutes=10)
    if wave == "hmi":                                      # HMI 1k magnetograms: one folder per day
        found = []
        for d in sorted({lo.date(), target.date(), hi.date()}):
            url = f"https://{host}/data/hmi/fits/{d:%Y/%m/%d}/"
            st, files = list_dir(url)
            found += [(abs((t - target).total_seconds()), t, name, url)
                      for (t, w), name in files.items() if w == "hmi" and lo <= t <= hi]
        if found:
            _, t, name, url = min(found)
            return "hmi", t, name, url
        return None
    trees = [("final", f"https://{host}/data/aia/synoptic")]
    if recent:
        trees.append(("nrt", f"https://{host}/data/aia/synoptic/nrt"))
    hours = [target.replace(minute=0, second=0)]                      # the target's own hour first
    hours += [h for h in sorted({lo.replace(minute=0, second=0), hi.replace(minute=0, second=0)}) if h not in hours]
    for tree, base in trees:
        found = []
        for k, h in enumerate(hours):
            url = f"{base}/{h:%Y/%m/%d}/H{h:%H}00/"
            st, files = list_dir(url)
            found += [(abs((t - target).total_seconds()), t, name, url)
                      for (t, w), name in files.items() if w == wave and lo <= t <= hi]
            if k == 0 and found and min(found)[0] <= 600:                # within 10 min: good enough
                break
        if found:
            _, t, name, url = min(found)
            return tree, t, name, url
    return None


def fetch(job, host, out, recent_days, now):
    target, wave = job
    recent = (now - target) <= timedelta(days=recent_days)
    row = {"target_utc": f"{target:%Y-%m-%dT%H:%M}", "wave": wave}
    c = candidates(host, target, wave, recent)
    if c is None:
        return {**row, "status": "missing"}
    tree, t, name, url = c
    dest = out / (wave if isinstance(wave, str) else f"{wave:04d}") / f"{target:%Y}" / name
    row.update(file=str(dest.relative_to(out)), tree=tree)
    if dest.exists() and dest.stat().st_size > 100_000:
        data = dest.open("rb").read(40000)
        size, status = dest.stat().st_size, "cached"
    else:
        st, data = http(url + name)
        if st != 200 or len(data) < 100_000:
            return {**row, "status": f"error_{st}"}
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(data)
        os.replace(tmp, dest)
        size, status = len(data), "ok"
    h = header(data)
    return {**row, "t_obs": h["T_OBS"] or h["T_REC"], "quality": h["QUALITY"], "exptime": h["EXPTIME"],
            "bytes": size, "status": status}


def write_index(out, rows):
    """Merge rows into index/index_<YYYY>.csv (latest status per target/wave wins)."""
    by_year = {}
    for r in rows:
        by_year.setdefault(r["target_utc"][:4], []).append(r)
    (out / "index").mkdir(parents=True, exist_ok=True)
    for y, rs in by_year.items():
        f = out / "index" / f"index_{y}.csv"
        old = {}
        if f.exists():
            with f.open() as fh:
                old = {(r["target_utc"], str(r["wave"])): r for r in csv.DictReader(fh)}
        for r in rs:
            old[(r["target_utc"], str(r["wave"]))] = r
        with f.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
            w.writeheader()
            for k in sorted(old):
                w.writerow(old[k])


def summary(out):
    files = sorted((out / "index").glob("index_*.csv"))
    if not files:
        print("no index files in", out / "index"); return
    print(f"{'year':6s} {'wave':>5s} {'targets':>8s} {'ok':>7s} {'missing':>8s} {'errors':>7s} {'q!=0':>6s}  GB")
    for f in files:
        rows = list(csv.DictReader(f.open()))
        for wave in sorted({r["wave"] for r in rows}, key=lambda w: (not w.isdigit(), w.zfill(5))):
            rs = [r for r in rows if r["wave"] == wave]
            ok = [r for r in rs if r["status"] in ("ok", "cached")]
            bad_q = sum(1 for r in ok if r["quality"] not in ("0", "0.0", ""))
            gb = sum(int(r["bytes"] or 0) for r in ok) / 1e9
            print(f"{f.stem[-4:]:6s} {wave:>5s} {len(rs):8d} {len(ok):7d} "
                  f"{sum(r['status'] == 'missing' for r in rs):8d} "
                  f"{sum(r['status'].startswith('error') for r in rs):7d} {bad_q:6d}  {gb:.2f}")


def main():
    now = datetime.now(timezone.utc)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int)
    ap.add_argument("--start", default=f"{FIRST_DAY:%Y-%m-%d}")
    ap.add_argument("--end", default=f"{now:%Y-%m-%d}")
    ap.add_argument("--times", default="05:40,11:40,17:40,23:40", help="target UT times, comma separated")
    ap.add_argument("--waves", default="193,211", help="AIA wavelengths and/or 'hmi' (1k magnetograms)")
    ap.add_argument("--host", default="jsoc1.stanford.edu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--recent-days", type=int, default=100000,
                    help="fall back to the NRT tree (kept since 2024-12-20) for targets this recent")
    ap.add_argument("--out", type=Path,
                    default=Path(os.environ.get("SWP_DATA", Path(__file__).resolve().parents[2] / "data"))
                    .expanduser() / "aia_synoptic")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary(a.out); return 0
    start = datetime.strptime(a.start, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end = datetime.strptime(a.end, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    if a.year:
        start = max(start, datetime(a.year, 1, 1, tzinfo=timezone.utc))
        end = min(end, datetime(a.year, 12, 31, tzinfo=timezone.utc))
    start = max(start, FIRST_DAY)
    times = [tuple(map(int, s.split(":"))) for s in a.times.split(",")]
    waves = [w if w == "hmi" else int(w) for w in a.waves.split(",")]
    jobs = []
    d = start
    while d <= end:
        for hh, mm in times:
            t = d.replace(hour=hh, minute=mm)
            if t <= now - timedelta(minutes=20):
                jobs += [(t, w) for w in waves]
        d += timedelta(days=1)
    print(f"X1 AIA synoptic · {start:%Y-%m-%d} -> {end:%Y-%m-%d} · {len(jobs)} images · waves {waves} · "
          f"times {a.times} · {a.threads} threads · out {a.out}", flush=True)
    t_start, rows, done = time.time(), [], 0
    with ThreadPoolExecutor(a.threads) as ex:
        for r in ex.map(lambda j: fetch(j, a.host, a.out, a.recent_days, now), jobs):
            rows.append(r)
            done += 1
            if done % 200 == 0:
                st = {}
                for x in rows:
                    st[x["status"]] = st.get(x["status"], 0) + 1
                print(f"  {done}/{len(jobs)} {st} {time.time() - t_start:.0f} s", flush=True)
                write_index(a.out, rows)
                with _lock:
                    _list_cache.clear()
    write_index(a.out, rows)
    st = {}
    for x in rows:
        st[x["status"]] = st.get(x["status"], 0) + 1
    print(f"done in {time.time() - t_start:.0f} s: {st}")
    return 0 if not any(k.startswith("error") for k in st) else 1


if __name__ == "__main__":
    sys.exit(main())
