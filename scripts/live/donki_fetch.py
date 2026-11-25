#!/usr/bin/env python3
"""Phase E2a (25 Nov): raw download of the CME sources, with a hash of every response, and the hourly API probe.

What the API does (step 0, checked 25 Nov with CME analysis 41050 of Sep 2025): WS/get/CMEAnalysis returns ONE row
per analysis, the latest version (its versionId and the submissionTime of THAT version: 41050 -> versionId 4,
14:51Z, while version 1 was submitted 14:04Z). The older versions are only in the web view
https://ccmc.gsfc.nasa.gov/DONKI/events/<id>/<version>/ (values + submittedDate to the second, embedded in the
page). The date range of a call cannot exceed 60 days (HTTP 400), so the DONKI lists go by calendar month; the
Scoreboard takes a whole year.

    python scripts/live/donki_fetch.py --what lists [--start 2010-06] [--refresh]     # API lists, ~600 calls
    python scripts/live/donki_fetch.py --what versions [--max 5000]                   # old versions (web view)
    python scripts/live/donki_fetch.py --what probe [--until 2026-11-26T18:00] [--every 3600]
    python scripts/live/donki_fetch.py --what summary

Files, under $SWP_DATA/donki/:
  raw/<kind>/<kind>_<period>.json     the response as received (kind: cmeanalysis, enlil, ips, scoreboard)
  raw/rc/icmetable2_<stamp>.htm       the Richardson & Cane page
  raw/versions/<id>_<v>.html          web view of version v of a nugget (CME analysis or WSA-ENLIL run)
  manifest.jsonl                      one line per download: url, final url, fetched_utc, status, seconds, bytes,
                                      sha256, n records, file (append only; the last line of a file is the current one)
  versions.jsonl                      parsed versions: id, version, submitted, speed, latitude, longitude, halfAngle, ...
  probe/probe.jsonl, probe/<stamp>_<host>_<kind>.json    the hourly probe (both hosts, window [now - 10 d, now])
Only the standard library, so it runs on a login node without the environment.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HOSTS = ("ccmc.gsfc.nasa.gov", "kauai.ccmc.gsfc.nasa.gov")      # official since 30 Sep 2026; the old one
RC_URL = "https://izw1.caltech.edu/ACE/ASC/DATA/level3/icmetable2.htm"
UA = {"User-Agent": "prisma-fdl/1 (FDL Benchlab solar wind; research download)"}
PATHS = {"cmeanalysis": "/DONKI/WS/get/CMEAnalysis?startDate={a}&endDate={b}&mostAccurateOnly=false"
                        "&completeEntryOnly=false&speed=0&halfAngle=0&catalog=ALL",
         "enlil": "/DONKI/WS/get/WSAEnlilSimulations?startDate={a}&endDate={b}",
         "ips": "/DONKI/WS/get/IPS?startDate={a}&endDate={b}&location=ALL&catalog=ALL",
         "scoreboard": "/CMESB-Earth/WS/get/predictions?CMEtimeStart={a}&CMEtimeEnd={b}"
                       "&skipNoArrivalObservedCMEs=false&closeOutCMEsOnly=false"}
VIEW = "/DONKI/events/{id}/{v}/"
UTC = dt.timezone.utc


def now():
    return dt.datetime.now(UTC)


def root():
    base = os.environ.get("SWP_DATA")
    if not base:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
        from swp.paths import DATA
        base = DATA
    return Path(base) / "donki"


def get(url, timeout=60, tries=3, pause=2.0):
    """-> dict(status, body, seconds, final_url, error). Never raises."""
    out = {"url": url, "status": None, "body": b"", "seconds": None, "final_url": None, "error": None}
    for k in range(tries):
        t = time.time()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                out.update(status=r.status, body=r.read(), final_url=r.geturl(), error=None)
        except urllib.error.HTTPError as e:
            out.update(status=e.code, body=e.read() or b"", final_url=e.geturl(), error=f"HTTP {e.code}")
        except Exception as e:  # noqa: BLE001  (timeouts, resets, DNS: all recorded)
            out.update(status=None, body=b"", error=f"{type(e).__name__}: {e}"[:200])
        out["seconds"] = round(time.time() - t, 3)
        out["tries"] = k + 1
        if out["status"] == 200 or (out["status"] or 0) in (400, 404):
            break
        time.sleep(pause * (k + 1))
    return out


def n_records(body):
    try:
        j = json.loads(body)
    except Exception:  # noqa: BLE001
        return None
    return len(j) if isinstance(j, list) else None


def record(man, r, file=None, **extra):
    line = {"url": r["url"], "final_url": r["final_url"], "fetched_utc": now().isoformat(timespec="seconds"),
            "status": r["status"], "seconds": r["seconds"], "tries": r.get("tries"), "bytes": len(r["body"]),
            "sha256": hashlib.sha256(r["body"]).hexdigest() if r["body"] else None, "error": r["error"],
            "file": file, **extra}
    with open(man, "a") as f:
        f.write(json.dumps(line) + "\n")
    return line


def months(start, end):
    """[(first day, last day)] of every calendar month from start (YYYY-MM) to the month of `end` (date)."""
    y, m = (int(x) for x in start.split("-")[:2])
    out = []
    while (y, m) <= (end.year, end.month):
        a = dt.date(y, m, 1)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        out.append((a, min(dt.date(y, m, 1) - dt.timedelta(days=1), end)))
    return out


def periods(kind, start, end):
    if kind != "scoreboard":
        return [(f"{a:%Y%m}", a, b) for a, b in months(start, end)]
    y0 = int(start[:4])
    return [(str(y), dt.date(y, 1, 1), min(dt.date(y, 12, 31), end)) for y in range(y0, end.year + 1)]


# ---------------------------------------------------------------- lists
def lists(R, start, refresh, host=HOSTS[0], pause=0.3):
    man = R / "manifest.jsonl"
    today = now().date()
    fresh = (today - dt.timedelta(days=62))                   # always download the last two months again
    bad = 0
    for kind, path in PATHS.items():
        d = R / "raw" / kind
        d.mkdir(parents=True, exist_ok=True)
        n_tot = 0
        for tag, a, b in periods(kind, start, today):
            f = d / f"{kind}_{tag}.json"
            if f.exists() and not refresh and b < fresh:
                n_tot += n_records(f.read_bytes()) or 0
                continue
            r = get(f"https://{host}{path.format(a=a.isoformat(), b=b.isoformat())}")
            n = n_records(r["body"])
            ok = r["status"] == 200 and n is not None
            if ok:
                f.write_bytes(r["body"])
                n_tot += n
            else:
                bad += 1
                print(f"  FAILED {kind} {tag}: status {r['status']} {r['error']} {r['body'][:120]!r}", flush=True)
            record(man, r, str(f.relative_to(R)) if ok else None, kind=kind, period=tag, n=n)
            time.sleep(pause)
        print(f"{kind}: {n_tot} records in {len(list(d.glob('*.json')))} files", flush=True)
    d = R / "raw" / "rc"
    d.mkdir(parents=True, exist_ok=True)
    r = get(RC_URL)
    if r["status"] == 200:
        f = d / f"icmetable2_{now():%Y%m%dT%H%MZ}.htm"
        f.write_bytes(r["body"])
        record(man, r, str(f.relative_to(R)), kind="rc")
        print(f"rc: {len(r['body'])} bytes, sha256 {hashlib.sha256(r['body']).hexdigest()[:16]}", flush=True)
    else:
        bad += 1
        record(man, r, None, kind="rc")
        print(f"  FAILED rc: {r['status']} {r['error']}", flush=True)
    print(f"lists done; failed calls: {bad}", flush=True)
    return bad


# ---------------------------------------------------------------- versions (web view)
_PUSH = re.compile(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)')


def view_event(html):
    """The record embedded in a DONKI web view page (Next.js payload) -> dict, or None."""
    text = "".join(json.loads(s) for s in _PUSH.findall(html))
    i = text.find('"event":{')
    if i < 0:
        return None
    try:
        ev, _ = json.JSONDecoder().raw_decode(text, i + len('"event":'))
    except ValueError:
        return None
    m = re.search(r'"versions":(\[[^\]]*\])', text)
    ev["_versions"] = json.loads(m.group(1)) if m else None
    return ev


def _d(x):
    return x[2:] if isinstance(x, str) and x.startswith("$D") else x


def version_row(ev, kind):
    """The fields of a version that matter for the leak audit."""
    nug = ev.get("nugget") or {}
    row = {"kind": kind, "id": ev.get("nuggetID"), "version": ev.get("nuggetVersionID"),
           "submitted": _d(nug.get("submittedDate")), "versions": ev.get("_versions"), "level": nug.get("level")}
    if kind == "cmeanalysis":
        row.update({k: _d(ev.get(k)) for k in ("speed", "latitude", "longitude", "halfAngle", "time21_5",
                                                "isMostAccurate", "measurementCreationTime", "height")})
        row["catalog"] = ev.get("catalog")
    else:
        row.update({k: _d(ev.get(k)) for k in ("modelCompletionTime", "estimatedShockArrivalTime", "estimatedDuration",
                                                "isEarthGB", "isMinorImpact", "Kp_90", "Kp_135", "Kp_180")})
    return row


def wanted_versions(R):
    """(kind, id, version) of every old version: analyses / runs whose current version is > 1."""
    want = []
    for f in sorted((R / "raw" / "cmeanalysis").glob("*.json")):
        for x in json.loads(f.read_bytes()):
            m = re.search(r"/CMEAnalysis/(\d+)/", x.get("link") or "")
            if m and (x.get("versionId") or 1) > 1:
                want += [("cmeanalysis", int(m.group(1)), v) for v in range(1, int(x["versionId"]) + 1)]
    for f in sorted((R / "raw" / "enlil").glob("*.json")):
        for x in json.loads(f.read_bytes()):
            m = re.fullmatch(r"WSA-ENLIL/(\d+)/(\d+)", x.get("simulationID") or "")
            if m and int(m.group(2)) > 1:
                want += [("enlil", int(m.group(1)), v) for v in range(1, int(m.group(2)) + 1)]
    return sorted(set(want))


def versions(R, limit, host=HOSTS[0], pause=0.25):
    man, d, out = R / "manifest.jsonl", R / "raw" / "versions", R / "versions.jsonl"
    d.mkdir(parents=True, exist_ok=True)
    want = wanted_versions(R)
    todo = [w for w in want if not (d / f"{w[1]}_{w[2]}.html").exists()]
    print(f"old versions: {len(want)} pages wanted ({len(set(w[1] for w in want))} nuggets), {len(todo)} to download, "
          f"limit {limit}", flush=True)
    bad = 0
    for i, (kind, nid, v) in enumerate(todo[:limit]):
        r = get(f"https://{host}{VIEW.format(id=nid, v=v)}", timeout=40)
        ev = view_event(r["body"].decode("utf-8", "replace")) if r["status"] == 200 else None
        ok = ev is not None and ev.get("nuggetVersionID") == v
        f = d / f"{nid}_{v}.html"
        if ok:
            f.write_bytes(r["body"])
            with open(out, "a") as o:
                o.write(json.dumps(version_row(ev, kind)) + "\n")
        else:
            bad += 1
        record(man, r, str(f.relative_to(R)) if ok else None, kind=f"version_{kind}", id=nid, version=v, parsed=ok)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{min(len(todo), limit)} pages, failed {bad}", flush=True)
        time.sleep(pause)
    print(f"versions done: {min(len(todo), limit) - bad} pages saved, {bad} failed, "
          f"{max(len(todo) - limit, 0)} left for another run", flush=True)
    return bad


# ---------------------------------------------------------------- probe
def probe_once(R, days=10):
    d = R / "probe"
    d.mkdir(parents=True, exist_ok=True)
    t = now()
    a, b = (t - dt.timedelta(days=days)).date().isoformat(), t.date().isoformat()
    rows = []
    for host in HOSTS:
        for kind, path in PATHS.items():
            r = get(f"https://{host}{path.format(a=a, b=b)}", timeout=30, tries=1)
            n = n_records(r["body"])
            f = d / f"{t:%Y%m%dT%H%MZ}_{host.split('.')[0]}_{kind}.json"
            if r["status"] == 200 and n is not None:
                f.write_bytes(r["body"])
            row = record(d / "probe.jsonl", r, f.name if f.exists() else None, host=host, kind=kind, n=n,
                         probe_utc=t.isoformat(timespec="seconds"))
            rows.append(row)
    print(f"probe {t:%Y-%m-%d %H:%MZ}: " + "; ".join(
        f"{x['host'].split('.')[0]} {x['kind']} {x['status']} {x['seconds']} s n={x['n']} {(x['sha256'] or '-')[:8]}"
        for x in rows), flush=True)
    return rows


def probe(R, until, every):
    while True:
        probe_once(R)
        if until is None or now() + dt.timedelta(seconds=every) > until:
            break
        time.sleep(every)


# ---------------------------------------------------------------- summary
def summary(R):
    for kind in PATHS:
        by, vers = {}, {}
        for f in sorted((R / "raw" / kind).glob("*.json")):
            j = json.loads(f.read_bytes())
            y = f.stem.split("_")[-1][:4]
            by[y] = by.get(y, 0) + len(j)
            for x in j:
                v = x.get("versionId")
                if v is None and x.get("simulationID"):
                    v = int(x["simulationID"].rsplit("/", 1)[-1])
                if v is not None:
                    vers[min(int(v), 4)] = vers.get(min(int(v), 4), 0) + 1
        print(f"{kind}: {sum(by.values())} records; per year {by}; current version 1 / 2 / 3 / >= 4: "
              f"{[vers.get(k, 0) for k in (1, 2, 3, 4)]}")
    v = R / "versions.jsonl"
    if v.exists():
        rows = [json.loads(x) for x in v.read_text().splitlines()]
        print(f"versions.jsonl: {len(rows)} versions of {len(set((r['kind'], r['id']) for r in rows))} nuggets")
    m = R / "manifest.jsonl"
    if m.exists():
        rows = [json.loads(x) for x in m.read_text().splitlines()]
        ok = [r for r in rows if r["status"] == 200]
        s = sorted(r["seconds"] for r in ok if r["seconds"] is not None)
        print(f"manifest: {len(rows)} downloads, {len(ok)} with status 200, "
              f"median {s[len(s) // 2] if s else None} s, max {s[-1] if s else None} s, "
              f"{sum(r['bytes'] for r in ok) / 1e6:.1f} MB")
    p = R / "probe" / "probe.jsonl"
    if p.exists():
        rows = [json.loads(x) for x in p.read_text().splitlines()]
        for host in HOSTS:
            for kind in PATHS:
                g = [r for r in rows if r["host"] == host and r["kind"] == kind]
                ok = [r for r in g if r["status"] == 200 and r["n"] is not None]
                s = sorted(r["seconds"] for r in ok)
                print(f"probe {host} {kind}: {len(ok)}/{len(g)} ok; seconds median {s[len(s) // 2] if s else None} "
                      f"max {s[-1] if s else None}; distinct responses {len(set(r['sha256'] for r in ok))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--what", required=True, choices=["lists", "versions", "probe", "summary"])
    ap.add_argument("--start", default="2010-06")
    ap.add_argument("--refresh", action="store_true", help="lists: download again the files that already exist")
    ap.add_argument("--max", type=int, default=100000, help="versions: pages per run")
    ap.add_argument("--until", default=None, help="probe: repeat until this UTC time (YYYY-MM-DDTHH:MM); once if absent")
    ap.add_argument("--every", type=int, default=3600)
    a = ap.parse_args()
    R = root()
    R.mkdir(parents=True, exist_ok=True)
    print(f"-> {R}", flush=True)
    if a.what == "lists":
        sys.exit(1 if lists(R, a.start, a.refresh) else 0)
    if a.what == "versions":
        versions(R, a.max)
    if a.what == "probe":
        probe(R, dt.datetime.fromisoformat(a.until).replace(tzinfo=UTC) if a.until else None, a.every)
    if a.what == "summary":
        summary(R)


if __name__ == "__main__":
    main()
