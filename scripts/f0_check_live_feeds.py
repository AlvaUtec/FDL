#!/usr/bin/env python3
"""F0 - live-data feasibility check for the Benchlab container.

Answers three questions with real requests (stdlib only, no conda env needed):
  1. NOAA SWPC rtsw JSON (rtsw_wind_1m / rtsw_mag_1m): how many hours does it
     really hold, which spacecraft (source) it carries, and is ACE among them.
  2. ACE text lists on sohoftp (monthly swepam/mag 1h + daily 1m): are they still
     updated after 2026-06-30, with what latency, and how much L1 history (168 h,
     27 d and 54 d recurrence windows) a container could rebuild from them.
  3. AIA synoptic 1024^2 on JSOC: retention of the NRT folder, latency of the
     final archive, 193/211 availability per day, plus Helioviewer / SDO JPEG
     as fallbacks.
It then prints the A/B decision and the domains that answered.

Usage (any machine with internet; Engaging login node recommended):
    python scripts/f0_check_live_feeds.py
    python scripts/f0_check_live_feeds.py --days 60 --out $SWP_RESULTS/f0
A JSON report f0_report_<UTC>.json is written to --out (default: current dir).
"""
import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

UA = "FDL-Benchlab-F0-check/1.0 (python-urllib)"
NOW = datetime.now(timezone.utc)
SOHO_MONTHLY = ["https://sohoftp.nascom.nasa.gov/sdb/ace/monthly",       # used by swp.data.ace_rtsw
                "https://sohoftp.nascom.nasa.gov/sdb/goes/ace/monthly"]  # path named in the to-do
SOHO_DAILY = ["https://sohoftp.nascom.nasa.gov/sdb/goes/ace/daily",
              "https://sohoftp.nascom.nasa.gov/sdb/ace/daily"]
SWPC = "https://services.swpc.noaa.gov"
JSOC_HOSTS = ["jsoc1.stanford.edu", "jsoc.stanford.edu"]
ACE_CUTOFF = datetime(2026, 7, 1, tzinfo=timezone.utc)   # "programmatic support for ACE ended 2026-06-30"
LOG = []                                                  # every request, for the domain list


# ----------------------------------------------------------------------------- HTTP
def get(url, timeout=30, retries=2, max_bytes=None):
    """GET -> dict(status, data, seconds, headers, error). Never raises."""
    t = time.time()
    err = None
    for k in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read(max_bytes) if max_bytes else r.read()
                out = dict(status=r.status, data=data, headers=dict(r.headers), error=None)
                break
        except urllib.error.HTTPError as e:
            out = dict(status=e.code, data=b"", headers=dict(e.headers or {}), error=f"HTTP {e.code}")
            break                                   # a 404 is an answer, do not retry
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
            out = dict(status=None, data=b"", headers={}, error=err)
            time.sleep(1 + k)
    out["seconds"] = round(time.time() - t, 2)
    LOG.append(dict(url=url, domain=urlparse(url).netloc, status=out["status"],
                    bytes=len(out["data"]), seconds=out["seconds"], error=out["error"]))
    return out


def listing(url):
    """Apache/nginx index page -> sorted list of entry names (dirs keep trailing '/')."""
    r = get(url if url.endswith("/") else url + "/")
    if r["status"] != 200:
        return None
    names = re.findall(r'href="([^"?#]+)"', r["data"].decode("utf-8", "replace"))
    return sorted({n for n in names if not n.startswith(("/", "..", "http")) and n != "./"})


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%MZ") if dt else None


def hours(td):
    return round(td.total_seconds() / 3600, 2) if td is not None else None


# ----------------------------------------------------------------------------- 1. rtsw JSON
def parse_time(s):
    s = str(s).replace("Z", "").replace(" ", "T")
    dt = datetime.fromisoformat(s[:19])
    return dt.replace(tzinfo=timezone.utc)


def rtsw_records(raw):
    js = json.loads(raw)
    if js and isinstance(js[0], list):                       # old products style: header row + rows
        hdr = js[0]
        js = [dict(zip(hdr, row)) for row in js[1:]]
    return js


def check_rtsw():
    out = {}
    for name, value_keys in [("rtsw_wind_1m", ["proton_speed", "speed"]), ("rtsw_mag_1m", ["bt"])]:
        url = f"{SWPC}/json/rtsw/{name}.json"
        r = get(url)
        res = dict(url=url, status=r["status"], bytes=len(r["data"]), error=r["error"])
        if r["status"] == 200:
            recs = rtsw_records(r["data"])
            res["n_records"] = len(recs)
            res["fields"] = sorted(recs[0].keys()) if recs else []
            vk = next((k for k in value_keys if recs and k in recs[0]), None)
            by_src = {}
            for rec in recs:
                by_src.setdefault(str(rec.get("source")), []).append(rec)
            res["sources"] = {}
            all_t = []
            for src, rs in sorted(by_src.items()):
                ts = sorted(parse_time(x["time_tag"]) for x in rs)
                all_t += ts
                steps = sorted((b - a).total_seconds() / 60 for a, b in zip(ts, ts[1:])) or [None]
                valid = sum(1 for x in rs if vk and x.get(vk) is not None)
                res["sources"][src] = dict(
                    n=len(rs), first=iso(ts[0]), last=iso(ts[-1]),
                    span_h=hours(ts[-1] - ts[0]), median_step_min=steps[len(steps) // 2],
                    n_active=sum(1 for x in rs if x.get("active") in (True, 1, "true")),
                    valid_frac=round(valid / len(rs), 3), value_key=vk,
                    latency_min=round((NOW - ts[-1]).total_seconds() / 60, 1))
            if all_t:
                res["first"], res["last"] = iso(min(all_t)), iso(max(all_t))
                res["span_h"] = hours(max(all_t) - min(all_t))
                res["latency_min"] = round((NOW - max(all_t)).total_seconds() / 60, 1)
            res["has_ACE"] = any(s.upper().startswith("ACE") for s in by_src)
            if name == "rtsw_wind_1m" and vk:                 # hourly means of ACE, to compare with sohoftp
                acc = {}
                for rec in by_src.get(next((s for s in by_src if s.upper().startswith("ACE")), ""), []):
                    if rec.get(vk) is None:
                        continue
                    h = parse_time(rec["time_tag"]).replace(minute=0, second=0)
                    acc.setdefault(h, []).append(float(rec[vk]))
                out["_ace_hourly"] = {h: sum(v) / len(v) for h, v in acc.items() if len(v) >= 30}
        out[name] = res
    # legacy endpoints: confirm what was retired and what still answers
    out["legacy"] = {}
    for path in ["/products/solar-wind/plasma-7-day.json", "/products/solar-wind/plasma-1-day.json",
                 "/text/ace-swepam.txt", "/json/ace/swepam/ace_swepam_1h.json"]:
        r = get(SWPC + path)
        out["legacy"][path] = dict(status=r["status"], bytes=len(r["data"]))
    return out


# ----------------------------------------------------------------------------- 2. ACE lists on sohoftp
_ISSUED = re.compile(r"^:Issued:\s+(\d{4}) (\w{3}) (\d{1,2}) (\d{4}) UT", re.M)


def parse_ace_list(text, n_values):
    """SWPC ACE list (1h or 1m) -> issued, rows [(time, status, values...)]."""
    m = _ISSUED.search(text)
    issued = (datetime.strptime(" ".join(m.groups()), "%Y %b %d %H%M").replace(tzinfo=timezone.utc)
              if m else None)
    rows = []
    for line in text.splitlines():
        f = line.split()
        if len(f) != 7 + n_values or not f[0].isdigit() or len(f[0]) != 4:
            continue
        t = datetime(int(f[0]), int(f[1]), int(f[2]), int(f[3][:2]), int(f[3][2:]), tzinfo=timezone.utc)
        rows.append((t, int(f[6]), *[float(x) for x in f[7:]]))
    return issued, rows


def summarize_list(text, product):
    nv = 3 if product.startswith("swepam") else 6
    issued, rows = parse_ace_list(text, nv)
    miss = -9999.9 if product.startswith("swepam") else -999.9
    vi = 3 if product.startswith("swepam") else 5          # Vp | Bt column inside the row tuple
    ok = [r for r in rows if r[1] == 0 and abs(r[vi] - miss) > 1e-6]
    return dict(issued=iso(issued), n_rows=len(rows),
                first=iso(rows[0][0]) if rows else None, last=iso(rows[-1][0]) if rows else None,
                last_valid=iso(ok[-1][0]) if ok else None,
                n_S0=sum(r[1] == 0 for r in rows), n_bad=sum(1 <= r[1] <= 8 for r in rows),
                n_S9=sum(r[1] == 9 for r in rows),
                valid_frac=round(len(ok) / len(rows), 3) if rows else None), ok


def month_range(a, b):
    y, m = a.year, a.month
    while (y, m) <= (b.year, b.month):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def check_sohoftp():
    out = dict(monthly={}, daily={}, mirror={})
    start = min(datetime(2026, 6, 1, tzinfo=timezone.utc), NOW - timedelta(days=75))
    base = SOHO_MONTHLY[0]
    vp = {}                                                   # hour -> Vp (S=0)
    for y, m in month_range(start, NOW):
        for prod in ["swepam_1h", "mag_1h"]:
            name = f"{y:04d}{m:02d}_ace_{prod}.txt"
            r = get(f"{base}/{name}")
            res = dict(status=r["status"], bytes=len(r["data"]))
            if r["status"] == 200:
                s, ok = summarize_list(r["data"].decode("ascii", "replace"), prod)
                res.update(s)
                if prod == "swepam_1h":
                    vp.update({row[0]: row[3] for row in ok})
            out["monthly"][name] = res
    # second path: same files? (only the current month)
    cur = f"{NOW:%Y%m}_ace_swepam_1h.txt"
    hashes = {}
    for b in SOHO_MONTHLY:
        r = get(f"{b}/{cur}")
        hashes[b] = hashlib.sha1(r["data"]).hexdigest()[:12] if r["status"] == 200 else None
        out["mirror"][b] = dict(status=r["status"], sha1=hashes[b])
    # daily 1-minute lists (today and yesterday)
    for b in SOHO_DAILY:
        for d in [NOW, NOW - timedelta(days=1)]:
            name = f"{d:%Y%m%d}_ace_swepam_1m.txt"
            r = get(f"{b}/{name}")
            res = dict(status=r["status"], bytes=len(r["data"]))
            if r["status"] == 200:
                s, _ = summarize_list(r["data"].decode("ascii", "replace"), "swepam_1m")
                res.update(s)
            out["daily"][f"{b}/{name}"] = res
    # does the list keep updating after 30 Jun 2026?
    post = [v for k, v in out["monthly"].items() if k.startswith(("202607", "202608", "202609", "202610",
                                                                    "202611", "202612")) and v.get("last_valid")]
    last_valid = max(vp) if vp else None
    out["updates_after_2026_06_30"] = bool(last_valid and last_valid >= ACE_CUTOFF)
    out["post_cutoff_files_with_data"] = len(post)
    out["last_valid_hour"] = iso(last_valid)
    out["latency_h"] = hours(NOW - (last_valid + timedelta(hours=1))) if last_valid else None
    out["history"] = history_windows(vp)
    out["_vp"] = vp
    return out


def history_windows(vp):
    """Coverage of the windows our features need, for t0 = the last 6-hour issue time."""
    t0 = NOW.replace(minute=0, second=0, microsecond=0)
    t0 -= timedelta(hours=t0.hour % 6)

    def frac(a, b):
        n = int((b - a).total_seconds() // 3600)
        return round(sum((a + timedelta(hours=i)) in vp for i in range(n)) / n, 3) if n > 0 else None

    res = dict(t0=iso(t0), earliest=iso(min(vp)) if vp else None)
    res["days_back"] = round((t0 - min(vp)).total_seconds() / 86400, 1) if vp else 0
    res["frac_last_24h"] = frac(t0 - timedelta(hours=24), t0)
    res["frac_last_168h"] = frac(t0 - timedelta(hours=168), t0)
    for rot in (1, 2):                                        # recurrence window: t0-27d*k -24 h ... +72 h
        c = t0 - timedelta(days=27 * rot)
        res[f"frac_rec{27 * rot}d"] = frac(c - timedelta(hours=24), c + timedelta(hours=72))
    # longest gap in the last 60 days
    gap, best, h = 0, 0, t0 - timedelta(days=60)
    while h < t0:
        gap = 0 if h in vp else gap + 1
        best = max(best, gap)
        h += timedelta(hours=1)
    res["longest_gap_60d_h"] = best
    return res


# ----------------------------------------------------------------------------- 3. AIA synoptic (JSOC) + fallbacks
_FITS = re.compile(r"AIA(\d{8})_(\d{4,6})_(\d{4})\.fits")


def fits_tobs(data):
    m = re.search(rb"T_OBS\s*=\s*'([^']+)'", data) or re.search(rb"DATE-OBS=\s*'([^']+)'", data)
    if not m:
        return None
    try:
        return parse_time(m.group(1).decode())
    except ValueError:
        return None


def check_jsoc(n_days, workers):
    out = dict(hosts={})
    host = None
    for h in JSOC_HOSTS:
        r = get(f"https://{h}/data/aia/synoptic/nrt/image_times.json")
        out["hosts"][h] = r["status"]
        if r["status"] == 200 and host is None:
            host = h
            out["nrt_image_times"] = json.loads(r["data"])
    if host is None:
        out["error"] = "no JSOC host answered"
        return out
    out["host"] = host
    syn = f"https://{host}/data/aia/synoptic"
    r = get(f"{syn}/image_times.json")
    out["final_image_times"] = json.loads(r["data"]) if r["status"] == 200 else None
    out["mostrecent"] = listing(f"{syn}/mostrecent")

    # oldest NRT day that still has FITS files: start at the oldest folder of the tree,
    # walk forward (max 40 probes), and cross-check the "first" field of image_times.json
    def day_has_files(d):
        hrs = [x for x in (listing(f"{syn}/nrt/{d:%Y/%m/%d}") or []) if x.startswith("H")]
        files = listing(f"{syn}/nrt/{d:%Y/%m/%d}/{hrs[0]}") if hrs else None
        return bool(files and any(_FITS.search(f) for f in files))

    years = [y for y in (listing(f"{syn}/nrt") or []) if re.fullmatch(r"\d{4}/", y)]
    out["nrt_years"] = years
    oldest = None
    if years:
        mos = [m for m in (listing(f"{syn}/nrt/{years[0]}") or []) if re.fullmatch(r"\d{2}/", m)]
        dys = [d for d in (listing(f"{syn}/nrt/{years[0]}{mos[0]}") or []) if re.fullmatch(r"\d{2}/", d)] if mos else []
        if dys:
            d = datetime(int(years[0][:4]), int(mos[0][:2]), int(dys[0][:2]), tzinfo=timezone.utc)
            out["nrt_tree_oldest_folder"] = f"{d:%Y-%m-%d}"
            for _ in range(40):
                if day_has_files(d):
                    oldest = d
                    break
                d += timedelta(days=1)
    first = (out.get("nrt_image_times") or {}).get("first")
    if first:
        f = datetime.strptime(first[:8], "%Y%m%d").replace(tzinfo=timezone.utc)
        out["nrt_image_times_first_has_files"] = day_has_files(f)
        if oldest is None and out["nrt_image_times_first_has_files"]:
            oldest = f
    out["nrt_oldest_day_with_files"] = oldest.strftime("%Y-%m-%d") if oldest else None
    out["nrt_retention_days"] = round((NOW - oldest).total_seconds() / 86400, 1) if oldest else None

    # per-day availability at 00 and 12 UT, NRT vs final archive
    days = [(NOW - timedelta(days=i)).replace(hour=0, minute=0, second=0, microsecond=0) for i in range(n_days)]

    def one_day(d):
        p = f"{d:%Y/%m/%d}"
        row = dict(day=f"{d:%Y-%m-%d}")
        hrs = listing(f"{syn}/nrt/{p}")
        row["nrt_hours"] = len([x for x in hrs if x.startswith("H")]) if hrs else 0
        for tree, key in [("nrt/", "nrt"), ("", "final")]:
            for hh in ("H0000", "H1200"):
                files = listing(f"{syn}/{tree}{p}/{hh}") or []
                waves = [m.group(3) for f in files for m in [_FITS.search(f)] if m]
                row[f"{key}_{hh}_193"] = waves.count("0193")
                row[f"{key}_{hh}_211"] = waves.count("0211")
        return row

    with ThreadPoolExecutor(workers) as ex:
        per_day = list(ex.map(one_day, days))
    out["per_day"] = per_day
    has = lambda r, k: r[f"{k}_H0000_193"] > 0 and r[f"{k}_H0000_211"] > 0  # noqa: E731
    out["nrt_days_with_193_211_at_00UT"] = sum(has(r, "nrt") for r in per_day)
    out["final_days_with_193_211_at_00UT"] = sum(has(r, "final") for r in per_day)
    newest_final = next((r["day"] for r in per_day if has(r, "final")), None)
    out["final_newest_day"] = newest_final
    if newest_final:
        out["final_latency_days"] = round((NOW - datetime.fromisoformat(newest_final).replace(
            tzinfo=timezone.utc)).total_seconds() / 86400, 1)

    # download test: newest NRT 193 file
    last = (out.get("nrt_image_times") or {}).get("last")
    if last:
        t = datetime.strptime(last, "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc)
        hdir = f"{syn}/nrt/{t:%Y/%m/%d}/H{t:%H}00"
        files = [f for f in (listing(hdir) or []) if f.endswith("_0193.fits")]
        if files:
            r = get(f"{hdir}/{files[-1]}")
            tobs = fits_tobs(r["data"])
            out["download_test"] = dict(file=files[-1], status=r["status"], bytes=len(r["data"]),
                                        seconds=r["seconds"], t_obs=iso(tobs),
                                        latency_min=round((NOW - tobs).total_seconds() / 60, 1) if tobs else None)
    return out


def check_fallbacks():
    out = dict(helioviewer={}, sdo_jpeg={})
    for lag in (0, 27, 54):
        for sid, wl in [(11, "193"), (12, "211")]:
            when = NOW - timedelta(days=lag)
            url = (f"https://api.helioviewer.org/v2/getClosestImage/?date={when:%Y-%m-%dT%H:%M:%S}Z"
                   f"&sourceId={sid}")
            r = get(url)
            res = dict(status=r["status"])
            if r["status"] == 200:
                try:
                    js = json.loads(r["data"])
                    res["date"] = js.get("date")
                    res["offset_h"] = hours(parse_time(js["date"]) - when) if js.get("date") else None
                except (ValueError, KeyError):
                    res["error"] = r["data"][:120].decode("utf-8", "replace")
            out["helioviewer"][f"{wl}_minus{lag}d"] = res
    for wl in ("0193", "0211"):
        r = get(f"https://sdo.gsfc.nasa.gov/assets/img/latest/latest_1024_{wl}.jpg")
        out["sdo_jpeg"][wl] = dict(status=r["status"], bytes=len(r["data"]),
                                   last_modified=r["headers"].get("Last-Modified"))
    return out


# ----------------------------------------------------------------------------- decision + report
def compare_ace(rtsw, soho):
    a, b = rtsw.pop("_ace_hourly", {}), soho.pop("_vp", {})
    common = sorted(set(a) & set(b))
    if not common:
        return dict(n_hours=0)
    d = [abs(a[h] - b[h]) for h in common]
    return dict(n_hours=len(common), mae_kms=round(sum(d) / len(d), 2), max_abs_kms=round(max(d), 2))


def decide(rtsw, soho, jsoc):
    h = soho.get("history", {})
    set_a = (soho.get("updates_after_2026_06_30") and (soho.get("latency_h") or 99) <= 12
             and (h.get("frac_last_168h") or 0) >= 0.6 and h.get("days_back", 0) >= 56)
    notes = []
    w = rtsw.get("rtsw_wind_1m", {})
    notes.append(f"rtsw_wind_1m: {w.get('span_h')} h, sources {list(w.get('sources', {}))}, ACE={w.get('has_ACE')}")
    notes.append(f"sohoftp ACE: last valid hour {soho.get('last_valid_hour')} (latency {soho.get('latency_h')} h), "
                 f"history {h.get('days_back')} d, 168h={h.get('frac_last_168h')}, "
                 f"27d={h.get('frac_rec27d')}, 54d={h.get('frac_rec54d')}")
    notes.append(f"AIA NRT retention {jsoc.get('nrt_retention_days')} d (oldest {jsoc.get('nrt_oldest_day_with_files')}), "
                 f"final archive latency {jsoc.get('final_latency_days')} d")
    return ("A" if set_a else "B"), notes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=60, help="days of AIA per-day availability to scan (default 60)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--skip-aia", action="store_true")
    a = ap.parse_args()
    print(f"F0 live-feed check · {iso(NOW)} · host python {sys.version.split()[0]}", flush=True)

    print("[1/4] NOAA rtsw JSON ...", flush=True)
    rtsw = check_rtsw()
    print("[2/4] ACE lists on sohoftp ...", flush=True)
    soho = check_sohoftp()
    print(f"[3/4] JSOC AIA synoptic ({a.days} days) ...", flush=True)
    jsoc = {} if a.skip_aia else check_jsoc(a.days, a.workers)
    print("[4/4] Helioviewer / SDO JPEG ...", flush=True)
    fb = check_fallbacks()

    cmp_ = compare_ace(rtsw, soho)
    choice, notes = decide(rtsw, soho, jsoc)
    domains = {}
    for e in LOG:
        d = domains.setdefault(e["domain"], dict(requests=0, ok=0, errors=set()))
        d["requests"] += 1
        d["ok"] += int(e["status"] is not None and e["status"] < 400)
        if e["error"] and not str(e["error"]).startswith("HTTP 404"):
            d["errors"].add(e["error"][:80])
    for d in domains.values():
        d["errors"] = sorted(d["errors"])

    report = dict(run_utc=iso(NOW), decision=choice, notes=notes, rtsw=rtsw, sohoftp=soho,
                  ace_rtsw_vs_sohoftp=cmp_, jsoc=jsoc, fallbacks=fb, domains=domains,
                  total_mb=round(sum(e["bytes"] for e in LOG) / 1e6, 2), requests=LOG)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"f0_report_{NOW:%Y%m%dT%H%MZ}.json"
    path.write_text(json.dumps(report, indent=1, default=str))

    # ---------------- console summary
    print("\n=== 1. rtsw JSON ===")
    for k in ("rtsw_wind_1m", "rtsw_mag_1m"):
        r = rtsw[k]
        print(f"{k}: status {r['status']}, {r.get('n_records')} records, span {r.get('span_h')} h, "
              f"newest {r.get('last')} (latency {r.get('latency_min')} min), ACE present: {r.get('has_ACE')}")
        for s, v in r.get("sources", {}).items():
            print(f"   {s:8s} n={v['n']:5d} {v['first']} -> {v['last']} span {v['span_h']} h, "
                  f"step {v['median_step_min']} min, active {v['n_active']}, valid {v['valid_frac']}")
    print("   legacy:", {k: v["status"] for k, v in rtsw["legacy"].items()})
    print("\n=== 2. ACE lists on sohoftp ===")
    for k, v in soho["monthly"].items():
        print(f"   {k}: {v['status']} issued {v.get('issued')} last {v.get('last')} "
              f"valid {v.get('valid_frac')} (S0 {v.get('n_S0')}, bad {v.get('n_bad')}, S9 {v.get('n_S9')})")
    for k, v in soho["daily"].items():
        print(f"   {k.split('/sdb/')[1]}: {v['status']} issued {v.get('issued')} last {v.get('last')}")
    print(f"   mirror sha1: {soho['mirror']}")
    print(f"   updates after 2026-06-30: {soho['updates_after_2026_06_30']} · latency {soho['latency_h']} h")
    print(f"   history: {soho['history']}")
    print(f"   rtsw ACE hourly vs sohoftp swepam_1h: {cmp_}")
    if jsoc:
        print("\n=== 3. JSOC AIA synoptic ===")
        for k in ("host", "hosts", "nrt_image_times", "final_image_times", "nrt_years",
                  "nrt_oldest_day_with_files", "nrt_retention_days", "nrt_days_with_193_211_at_00UT",
                  "final_days_with_193_211_at_00UT", "final_newest_day", "final_latency_days", "download_test"):
            print(f"   {k}: {jsoc.get(k)}")
        print(f"   mostrecent/: {jsoc.get('mostrecent')}")
    print("\n=== 4. Fallbacks ===")
    for k, v in fb["helioviewer"].items():
        print(f"   helioviewer {k}: {v}")
    print(f"   sdo jpeg: {fb['sdo_jpeg']}")
    print("\n=== Domains ===")
    for d, v in sorted(domains.items()):
        print(f"   {d:32s} {v['ok']}/{v['requests']} ok {v['errors'][:2] if v['errors'] else ''}")
    print(f"\nDECISION: set {choice}")
    for n in notes:
        print("   -", n)
    print(f"Total downloaded {report['total_mb']} MB · report -> {path}")


if __name__ == "__main__":
    main()
